//! Verified FlatBuffers envelopes. No untrusted bytes are read using unchecked APIs.
use crate::engine::Outcome;
use anyhow::{bail, Context, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use uuid::Uuid;

#[allow(dead_code, unused_imports, clippy::all)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/cognitive_generated.rs"));
}
use generated::cognitive as fb;

const MAX_FRAME: usize = 256 * 1024;

fn encode_availability(value: crate::fabric::Availability) -> fb::ToolAvailability {
    use crate::fabric::Availability::*;
    match value {
        Unknown => fb::ToolAvailability::Unknown,
        Connected => fb::ToolAvailability::Connected,
        InUse => fb::ToolAvailability::InUse,
        Closed => fb::ToolAvailability::Closed,
        Expired => fb::ToolAvailability::Expired,
        Exhausted => fb::ToolAvailability::Exhausted,
    }
}
fn decode_availability(value: fb::ToolAvailability) -> Result<crate::fabric::Availability> {
    use crate::fabric::Availability::*;
    Ok(match value {
        fb::ToolAvailability::Unknown => Unknown,
        fb::ToolAvailability::Connected => Connected,
        fb::ToolAvailability::InUse => InUse,
        fb::ToolAvailability::Closed => Closed,
        fb::ToolAvailability::Expired => Expired,
        fb::ToolAvailability::Exhausted => Exhausted,
        _ => bail!("Unknown tool availability"),
    })
}
fn validate_tool_modules(modules: &[crate::fabric::tools::ModuleStatus]) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    if modules.len() > 128 {
        bail!("Too many discovered tool versions")
    }
    let mut versions = BTreeSet::new();
    let mut active = BTreeSet::new();
    let mut capabilities = BTreeMap::new();
    let mut active_capabilities = BTreeMap::new();
    for module in modules {
        let descriptor = &module.descriptor;
        descriptor.validate()?;
        if module.active
            && active_capabilities
                .insert(&descriptor.capability, module.routing_rank.is_some())
                .is_some_and(|ranked| !ranked || module.routing_rank.is_none())
        {
            bail!("Conflicting discovered active tool capabilities")
        }
        if module.routing_rank.is_some_and(|rank| rank > 1_000_000)
            || !versions.insert((&descriptor.id, &descriptor.version))
            || (module.active && !active.insert(&descriptor.id))
            || capabilities
                .insert(&descriptor.id, &descriptor.capability)
                .is_some_and(|prior| prior != &descriptor.capability)
        {
            bail!("Invalid discovered tool version inventory")
        }
    }
    if active.len() > 32 {
        bail!("Too many active tool modules")
    }
    Ok(())
}

fn validate_inference_modules(modules: &[crate::fabric::ModuleStatus]) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};
    if modules.len() > 128 {
        bail!("Too many discovered inference versions")
    }
    let mut versions = BTreeSet::new();
    let mut active = BTreeSet::new();
    let mut roles = BTreeMap::new();
    for module in modules {
        let d = &module.descriptor;
        d.validate()?;
        if module.queued_requests.is_some_and(|queued| queued > 4)
            || module.queued_requests.is_some() != module.processing_request.is_some()
            || module.routing_rank.is_some_and(|rank| rank > 1_000_000)
            || !versions.insert((&d.id, &d.version))
            || (module.active && !active.insert(&d.id))
        {
            bail!("Invalid discovered inference version inventory")
        }
        if module.active {
            for role in &d.roles {
                if roles
                    .insert(role, module.routing_rank.is_some())
                    .is_some_and(|ranked| !ranked || module.routing_rank.is_none())
                {
                    bail!("Conflicting discovered inference roles")
                }
            }
        }
    }
    if active.len() > 32 {
        bail!("Too many active inference modules")
    }
    Ok(())
}

fn validate_stream(state: Option<&str>, has_progress: bool) -> Result<()> {
    if let Some(state) = state {
        if !has_progress || !matches!(state, "update" | "complete" | "timeout") {
            bail!("Invalid progress stream state")
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlAction {
    Status,
    CancelActive,
    Stop,
    Modules,
    ToolModules,
    InferenceModules,
    TaskProgress,
    CancelTask,
    SubscribeProgress,
}

#[derive(Clone, Debug)]
pub enum Message {
    Control {
        id: String,
        action: ControlAction,
        task_id: Option<String>,
        after: u64,
    },
    ControlReply {
        id: String,
        active: bool,
        accepted: bool,
        modules: Vec<crate::fabric::ModuleDescriptor>,
        tool_modules: Vec<crate::fabric::tools::ModuleStatus>,
        inference_modules: Vec<crate::fabric::ModuleStatus>,
        active_task_id: Option<String>,
        progress: Option<(String, crate::events::ProgressPage)>,
        stream_state: Option<String>,
    },
    Ask {
        id: String,
        query: String,
        mode: String,
        conversation_ref: Option<String>,
        project_ref: Option<String>,
        explain: bool,
    },
    Reply {
        id: String,
        outcome: Outcome,
    },
    Error {
        id: String,
        message: String,
    },
}

fn validate_control(action: ControlAction, task: Option<&str>, after: u64) -> Result<()> {
    if matches!(
        action,
        ControlAction::TaskProgress | ControlAction::CancelTask | ControlAction::SubscribeProgress
    ) {
        uuid::Uuid::parse_str(task.context("Task control requires a task UUID")?)?;
    } else if task.is_some() {
        bail!("Unexpected task identity on service control")
    }
    if after > i64::MAX as u64
        || (!matches!(
            action,
            ControlAction::TaskProgress | ControlAction::SubscribeProgress
        ) && after != 0)
    {
        bail!("Invalid progress cursor")
    }
    Ok(())
}
fn validate_page(task: &str, page: &crate::events::ProgressPage) -> Result<()> {
    uuid::Uuid::parse_str(task)?;
    if page.events.len() > 32 || page.cursor > i64::MAX as u64 {
        bail!("Invalid progress page bounds")
    }
    let mut last = 0;
    for event in &page.events {
        if event.task_id != task || event.sequence <= last || event.sequence > page.cursor {
            bail!("Progress page task or sequence mismatch")
        }
        last = event.sequence;
    }
    Ok(())
}

pub fn encode(message: &Message) -> Result<Vec<u8>> {
    if let Message::Ask {
        query,
        conversation_ref,
        project_ref,
        ..
    } = message
    {
        if query.trim().is_empty() || query.len() > 12_000 {
            bail!("Query is empty or exceeds 12,000 bytes")
        }
        if let Some(reference) = conversation_ref {
            uuid::Uuid::parse_str(reference)?;
        }
        if let Some(reference) = project_ref {
            crate::projects::Selection::parse(reference)?;
        }
    }
    let mut builder = flatbuffers::FlatBufferBuilder::with_capacity(4096);
    let id = match message {
        Message::Ask { id, .. }
        | Message::Reply { id, .. }
        | Message::Error { id, .. }
        | Message::Control { id, .. }
        | Message::ControlReply { id, .. } => id,
    };
    if id.is_empty() || id.len() > 128 {
        bail!("Invalid request correlation ID")
    }
    let request_id = builder.create_string(id);
    let mut args = fb::EnvelopeArgs {
        version: 1,
        request_id: Some(request_id),
        ..Default::default()
    };
    match message {
        Message::Control {
            action,
            task_id,
            after,
            ..
        } => {
            validate_control(*action, task_id.as_deref(), *after)?;
            let task_id = task_id.as_ref().map(|id| builder.create_string(id));
            args.kind = fb::MessageKind::Control;
            args.control = Some(fb::ControlRequest::create(
                &mut builder,
                &fb::ControlRequestArgs {
                    action: match action {
                        ControlAction::Status => fb::ControlAction::Status,
                        ControlAction::CancelActive => fb::ControlAction::CancelActive,
                        ControlAction::Stop => fb::ControlAction::Stop,
                        ControlAction::Modules => fb::ControlAction::Modules,
                        ControlAction::ToolModules => fb::ControlAction::ToolModules,
                        ControlAction::InferenceModules => fb::ControlAction::InferenceModules,
                        ControlAction::TaskProgress => fb::ControlAction::TaskProgress,
                        ControlAction::CancelTask => fb::ControlAction::CancelTask,
                        ControlAction::SubscribeProgress => fb::ControlAction::SubscribeProgress,
                    },
                    task_id,
                    after_sequence: *after,
                },
            ));
        }
        Message::ControlReply {
            active,
            accepted,
            modules,
            tool_modules,
            inference_modules,
            active_task_id,
            progress,
            stream_state,
            ..
        } => {
            if active_task_id.is_some() && !active {
                bail!("Inactive response cannot identify an active task")
            }
            args.kind = fb::MessageKind::ControlResponse;
            validate_stream(stream_state.as_deref(), progress.is_some())?;
            let stream_state = stream_state
                .as_ref()
                .map(|state| builder.create_string(state));
            if modules.len() > 32 {
                bail!("Too many discovered modules")
            }
            let mut encoded = Vec::new();
            for module in modules {
                module.validate()?;
                let id = builder.create_string(&module.id);
                let version = builder.create_string(&module.version);
                let roles = module
                    .roles
                    .iter()
                    .map(|role| builder.create_string(role))
                    .collect::<Vec<_>>();
                let roles = builder.create_vector(&roles);
                encoded.push(fb::ModuleInfo::create(
                    &mut builder,
                    &fb::ModuleInfoArgs {
                        id: Some(id),
                        version: Some(version),
                        roles: Some(roles),
                    },
                ));
            }
            let modules = builder.create_vector(&encoded);
            validate_inference_modules(inference_modules)?;
            let mut encoded_inference = Vec::new();
            for module in inference_modules {
                let d = &module.descriptor;
                let id = builder.create_string(&d.id);
                let version = builder.create_string(&d.version);
                let roles = d
                    .roles
                    .iter()
                    .map(|role| builder.create_string(role))
                    .collect::<Vec<_>>();
                let roles = builder.create_vector(&roles);
                let descriptor = fb::ModuleInfo::create(
                    &mut builder,
                    &fb::ModuleInfoArgs {
                        id: Some(id),
                        version: Some(version),
                        roles: Some(roles),
                    },
                );
                encoded_inference.push(fb::InferenceModuleInfo::create(
                    &mut builder,
                    &fb::InferenceModuleInfoArgs {
                        descriptor: Some(descriptor),
                        active: module.active,
                        availability: encode_availability(module.availability),
                        routing_rank: module.routing_rank,
                        queued_requests: module.queued_requests,
                        processing_request: module.processing_request,
                    },
                ));
            }
            let inference_modules = builder.create_vector(&encoded_inference);
            validate_tool_modules(tool_modules)?;
            let mut encoded_tools = Vec::new();
            for module in tool_modules {
                let args = fb::ToolModuleInfoArgs {
                    id: Some(builder.create_string(&module.descriptor.id)),
                    version: Some(builder.create_string(&module.descriptor.version)),
                    capability: Some(builder.create_string(&module.descriptor.capability)),
                    active: module.active,
                    availability: encode_availability(module.availability),
                    routing_rank: module.routing_rank,
                };
                encoded_tools.push(fb::ToolModuleInfo::create(&mut builder, &args));
            }
            let tool_modules = builder.create_vector(&encoded_tools);
            let active_task_id = active_task_id
                .as_ref()
                .map(|id| -> Result<_> {
                    uuid::Uuid::parse_str(id)?;
                    Ok(builder.create_string(id))
                })
                .transpose()?;
            let progress = if let Some((task, page)) = progress {
                validate_page(task, page)?;
                let task = builder.create_string(task);
                let mut frames = Vec::new();
                for event in &page.events {
                    let bytes = event.encode()?;
                    let data = builder.create_vector(&bytes);
                    frames.push(fb::ProgressFrame::create(
                        &mut builder,
                        &fb::ProgressFrameArgs { data: Some(data) },
                    ));
                }
                let events = builder.create_vector(&frames);
                Some(fb::ProgressPage::create(
                    &mut builder,
                    &fb::ProgressPageArgs {
                        task_id: Some(task),
                        cursor: page.cursor,
                        more: page.more,
                        events: Some(events),
                    },
                ))
            } else {
                None
            };
            args.control_response = Some(fb::ControlResponse::create(
                &mut builder,
                &fb::ControlResponseArgs {
                    active: *active,
                    accepted: *accepted,
                    modules: Some(modules),
                    tool_modules: Some(tool_modules),
                    inference_modules: Some(inference_modules),
                    active_task_id,
                    progress,
                    stream_state,
                },
            ));
        }
        Message::Ask {
            query,
            mode,
            conversation_ref,
            project_ref,
            explain,
            ..
        } => {
            args.kind = fb::MessageKind::Request;
            let q = builder.create_string(query);
            let mode = match mode.as_str() {
                "fast" => fb::ReasoningMode::Fast,
                "standard" => fb::ReasoningMode::Standard,
                "deep" => fb::ReasoningMode::Deep,
                "research" => fb::ReasoningMode::Research,
                _ => bail!("Unknown reasoning mode"),
            };
            let reference = conversation_ref
                .as_ref()
                .map(|reference| builder.create_string(reference));
            let project_ref = project_ref
                .as_ref()
                .map(|reference| builder.create_string(reference));
            let ask = fb::AskRequest::create(
                &mut builder,
                &fb::AskRequestArgs {
                    query: Some(q),
                    mode,
                    conversation_ref: reference,
                    explain: *explain,
                    project_ref,
                },
            );
            args.request = Some(ask);
        }
        Message::Reply { outcome, .. } => {
            args.kind = fb::MessageKind::Response;
            let task_id = builder.create_string(&outcome.task_id);
            let answer = builder.create_string(&outcome.answer);
            let status = builder.create_string(&outcome.status);
            let evidence = outcome
                .evidence
                .iter()
                .map(|s| builder.create_string(s))
                .collect::<Vec<_>>();
            let evidence = builder.create_vector(&evidence);
            let skills = outcome
                .skills
                .iter()
                .map(|s| builder.create_string(s))
                .collect::<Vec<_>>();
            let skills = builder.create_vector(&skills);
            let resources = fb::ResourceUsage::create(
                &mut builder,
                &fb::ResourceUsageArgs {
                    reserved_output_tokens: outcome.resources.reserved_output_tokens as u64,
                    prompt_bytes: outcome.resources.prompt_bytes as u64,
                    input_tokens: outcome.resources.input_tokens,
                    output_tokens: outcome.resources.output_tokens,
                    inference_ms: outcome.resources.inference_ms,
                    tool_calls: outcome.resources.tool_calls,
                    queue_wait_ms: outcome.resources.queue_wait_ms,
                    process_rss_bytes: outcome.resources.process_rss_bytes,
                    process_lifetime_peak_rss_bytes: outcome
                        .resources
                        .process_lifetime_peak_rss_bytes,
                },
            );
            let stop_reason = builder.create_string(&outcome.stop_reason);
            let reply = fb::AskResponse::create(
                &mut builder,
                &fb::AskResponseArgs {
                    task_id: Some(task_id),
                    answer: Some(answer),
                    status: Some(status),
                    model_calls: outcome.calls,
                    cycles: outcome.cycles,
                    elapsed_ms: outcome.elapsed_ms,
                    evidence: Some(evidence),
                    skills: Some(skills),
                    resources: Some(resources),
                    stop_reason: Some(stop_reason),
                },
            );
            args.response = Some(reply);
        }
        Message::Error { message, .. } => {
            args.kind = fb::MessageKind::Error;
            let detail = builder.create_string(message);
            let error = fb::ProtocolError::create(
                &mut builder,
                &fb::ProtocolErrorArgs {
                    message: Some(detail),
                },
            );
            args.error = Some(error);
        }
    }
    let root = fb::Envelope::create(&mut builder, &args);
    builder.finish(root, Some("COGF"));
    let body = builder.finished_data();
    if body.len() > MAX_FRAME {
        bail!("Message exceeds maximum frame size")
    }
    Ok(body.to_vec())
}

pub fn decode(body: &[u8]) -> Result<Message> {
    if body.len() < 8 || body.len() > MAX_FRAME {
        bail!("Invalid FlatBuffers frame length")
    }
    if !flatbuffers::buffer_has_identifier(body, "COGF", false) {
        bail!("Invalid FlatBuffers file identifier")
    }
    let options = flatbuffers::VerifierOptions {
        max_depth: 32,
        max_tables: 4096,
        max_apparent_size: 1_048_576,
        ..Default::default()
    };
    let envelope =
        fb::root_as_envelope_with_opts(&options, body).context("Invalid FlatBuffers message")?;
    if envelope.version() != 1 {
        bail!("Unsupported protocol version")
    }
    let id = envelope.request_id().to_string();
    if id.is_empty() || id.len() > 128 {
        bail!("Invalid request correlation ID")
    }
    let fields = [
        envelope.request().is_some(),
        envelope.response().is_some(),
        envelope.error().is_some(),
        envelope.control().is_some(),
        envelope.control_response().is_some(),
    ];
    if fields.into_iter().filter(|present| *present).count() != 1 {
        bail!("Envelope must contain exactly one payload")
    }
    match envelope.kind() {
        fb::MessageKind::Control => {
            let control = envelope.control().context("Missing control request")?;
            let action = match control.action() {
                fb::ControlAction::Status => ControlAction::Status,
                fb::ControlAction::CancelActive => ControlAction::CancelActive,
                fb::ControlAction::Stop => ControlAction::Stop,
                fb::ControlAction::Modules => ControlAction::Modules,
                fb::ControlAction::ToolModules => ControlAction::ToolModules,
                fb::ControlAction::InferenceModules => ControlAction::InferenceModules,
                fb::ControlAction::TaskProgress => ControlAction::TaskProgress,
                fb::ControlAction::CancelTask => ControlAction::CancelTask,
                fb::ControlAction::SubscribeProgress => ControlAction::SubscribeProgress,
                _ => bail!("Unknown control action"),
            };
            let task_id = control.task_id().map(String::from);
            let after = control.after_sequence();
            validate_control(action, task_id.as_deref(), after)?;
            Ok(Message::Control {
                id,
                action,
                task_id,
                after,
            })
        }
        fb::MessageKind::ControlResponse => {
            let response = envelope
                .control_response()
                .context("Missing control response")?;
            let mut modules = Vec::new();
            if let Some(entries) = response.modules() {
                if entries.len() > 32 {
                    bail!("Too many discovered modules")
                }
                for entry in entries.iter() {
                    if entry.id().is_empty()
                        || entry.id().len() > 64
                        || entry.version().len() > 128
                        || entry.roles().is_none_or(|roles| {
                            roles.is_empty()
                                || roles.len() > crate::fabric::protocol::ROLES.len()
                                || roles
                                    .iter()
                                    .any(|role| !crate::fabric::protocol::ROLES.contains(&role))
                        })
                    {
                        bail!("Invalid discovered inference field bounds")
                    }
                    let descriptor = crate::fabric::ModuleDescriptor {
                        id: entry.id().into(),
                        version: entry.version().into(),
                        roles: entry
                            .roles()
                            .map(|roles| roles.iter().map(str::to_string).collect())
                            .unwrap_or_default(),
                    };
                    descriptor.validate()?;
                    modules.push(descriptor);
                }
            }
            let active_task_id = response.active_task_id().map(String::from);
            let mut tool_modules = Vec::new();
            if let Some(entries) = response.tool_modules() {
                if entries.len() > 128 {
                    bail!("Too many discovered tool versions")
                }
                for entry in entries {
                    // Shared FlatBuffers strings can be referenced many times. Bound
                    // borrowed fields before copying to prevent allocation amplification.
                    if entry.id().is_empty()
                        || entry.id().len() > 64
                        || entry.version().len() > 64
                        || !matches!(entry.capability(), "math.evaluate" | "sql.query")
                    {
                        bail!("Invalid discovered tool field bounds")
                    }
                    let availability = decode_availability(entry.availability())?;
                    tool_modules.push(crate::fabric::tools::ModuleStatus {
                        descriptor: crate::fabric::tools::Descriptor {
                            id: entry.id().into(),
                            version: entry.version().into(),
                            capability: entry.capability().into(),
                        },
                        active: entry.active(),
                        availability,
                        routing_rank: entry.routing_rank(),
                    });
                }
            }
            validate_tool_modules(&tool_modules)?;
            let mut inference_modules = Vec::new();
            if let Some(entries) = response.inference_modules() {
                if entries.len() > 128 {
                    bail!("Too many discovered inference versions")
                }
                for entry in entries {
                    let d = entry.descriptor();
                    if d.id().is_empty()
                        || d.id().len() > 64
                        || d.version().len() > 128
                        || d.roles().is_none_or(|roles| {
                            roles.is_empty()
                                || roles.len() > crate::fabric::protocol::ROLES.len()
                                || roles
                                    .iter()
                                    .any(|role| !crate::fabric::protocol::ROLES.contains(&role))
                        })
                    {
                        bail!("Invalid discovered inference field bounds")
                    }
                    inference_modules.push(crate::fabric::ModuleStatus {
                        descriptor: crate::fabric::ModuleDescriptor {
                            id: d.id().into(),
                            version: d.version().into(),
                            roles: d.roles().unwrap().iter().map(String::from).collect(),
                        },
                        active: entry.active(),
                        availability: decode_availability(entry.availability())?,
                        routing_rank: entry.routing_rank(),
                        queued_requests: entry.queued_requests(),
                        processing_request: entry.processing_request(),
                    });
                }
            }
            validate_inference_modules(&inference_modules)?;

            if active_task_id.is_some() && !response.active() {
                bail!("Inactive response cannot identify an active task")
            }
            if let Some(id) = &active_task_id {
                uuid::Uuid::parse_str(id)?;
            }
            let progress = if let Some(page) = response.progress() {
                let mut events = Vec::new();
                if let Some(frames) = page.events() {
                    if frames.len() > 32 {
                        bail!("Progress page exceeds event limit")
                    }
                    for frame in frames.iter() {
                        events.push(crate::events::Progress::decode(frame.data().bytes())?);
                    }
                }
                let task = page.task_id().to_string();
                let page = crate::events::ProgressPage {
                    cursor: page.cursor(),
                    more: page.more(),
                    events,
                };
                validate_page(&task, &page)?;
                Some((task, page))
            } else {
                None
            };
            Ok(Message::ControlReply {
                id,
                active: response.active(),
                accepted: response.accepted(),
                modules,
                tool_modules,
                inference_modules,
                active_task_id,
                progress,
                stream_state: {
                    validate_stream(response.stream_state(), response.progress().is_some())?;
                    response.stream_state().map(String::from)
                },
            })
        }
        fb::MessageKind::Request => {
            if envelope.response().is_some() || envelope.error().is_some() {
                bail!("Ambiguous request envelope")
            }
            let req = envelope.request().context("Missing request")?;
            if req.query().trim().is_empty() || req.query().len() > 12_000 {
                bail!("Invalid request query bounds")
            }
            if let Some(reference) = req.conversation_ref() {
                uuid::Uuid::parse_str(reference)?;
            }
            let project_ref = req.project_ref().map(str::to_string);
            if let Some(reference) = project_ref.as_deref() {
                crate::projects::Selection::parse(reference)?;
            }
            let mode = match req.mode() {
                fb::ReasoningMode::Fast => "fast",
                fb::ReasoningMode::Standard => "standard",
                fb::ReasoningMode::Deep => "deep",
                fb::ReasoningMode::Research => "research",
                _ => bail!("Invalid reasoning mode"),
            };
            Ok(Message::Ask {
                id,
                query: req.query().to_string(),
                mode: mode.to_string(),
                conversation_ref: req.conversation_ref().map(str::to_string),
                project_ref,
                explain: req.explain(),
            })
        }
        fb::MessageKind::Response => {
            if envelope.request().is_some() || envelope.error().is_some() {
                bail!("Ambiguous response envelope")
            }
            let r = envelope.response().context("Missing response")?;
            if r.resources()
                .and_then(|usage| usage.queue_wait_ms())
                .is_some_and(|ms| !ms.is_finite() || !(0.0..=300_000.0).contains(&ms))
            {
                bail!("Invalid queue wait metric")
            }
            Ok(Message::Reply {
                id,
                outcome: Outcome {
                    task_id: r.task_id().to_string(),
                    answer: r.answer().to_string(),
                    status: r.status().to_string(),
                    calls: r.model_calls(),
                    cycles: r.cycles(),
                    elapsed_ms: r.elapsed_ms(),
                    stop_reason: r.stop_reason().unwrap_or("").to_string(),
                    resources: r
                        .resources()
                        .map(|usage| crate::reasoning::Resources {
                            calls: r.model_calls(),
                            cycles: r.cycles(),
                            reserved_output_tokens: usage.reserved_output_tokens() as usize,
                            prompt_bytes: usage.prompt_bytes() as usize,
                            input_tokens: usage.input_tokens(),
                            output_tokens: usage.output_tokens(),
                            inference_ms: usage.inference_ms(),
                            queue_wait_ms: usage.queue_wait_ms(),
                            process_rss_bytes: usage.process_rss_bytes(),
                            process_lifetime_peak_rss_bytes: usage
                                .process_lifetime_peak_rss_bytes(),
                            tool_calls: usage.tool_calls(),
                        })
                        .unwrap_or_default(),
                    evidence: r
                        .evidence()
                        .map(|v| v.iter().map(str::to_string).collect())
                        .unwrap_or_default(),
                    skills: r
                        .skills()
                        .map(|v| v.iter().map(str::to_string).collect())
                        .unwrap_or_default(),
                },
            })
        }
        fb::MessageKind::Error => {
            if envelope.request().is_some() || envelope.response().is_some() {
                bail!("Ambiguous error envelope")
            }
            let err = envelope.error().context("Missing protocol error")?;
            Ok(Message::Error {
                id,
                message: err.message().to_string(),
            })
        }
        _ => bail!("Unknown message kind"),
    }
}

pub async fn write_message<W: AsyncWrite + Unpin>(writer: &mut W, message: &Message) -> Result<()> {
    let bytes = encode(message)?;
    writer
        .write_all(&(bytes.len() as u32).to_be_bytes())
        .await?;
    writer.write_all(&bytes).await?;
    writer.flush().await?;
    Ok(())
}

pub async fn read_message<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Message> {
    let len = reader.read_u32().await? as usize;
    if len == 0 || len > MAX_FRAME {
        bail!("Invalid frame length")
    }
    let mut buffer = vec![0u8; len];
    reader.read_exact(&mut buffer).await?;
    decode(&buffer)
}

pub fn new_request(query: String, mode: String) -> Message {
    Message::Ask {
        id: Uuid::new_v4().to_string(),
        query,
        mode,
        conversation_ref: None,
        project_ref: None,
        explain: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_inventory_preserves_inactive_versions_and_ranked_states() {
        use crate::fabric::{Availability, ModuleDescriptor, ModuleStatus};
        let inventory = [
            Availability::Unknown,
            Availability::Connected,
            Availability::InUse,
            Availability::Closed,
            Availability::Expired,
            Availability::Exhausted,
        ]
        .into_iter()
        .enumerate()
        .map(|(n, availability)| ModuleStatus {
            descriptor: ModuleDescriptor {
                id: format!("inference.{n}"),
                version: "1.0.0".into(),
                roles: vec!["solver".into()],
            },
            active: n < 3,
            availability,
            routing_rank: Some(n as u32),
            queued_requests: Some((n % 5) as u32),
            processing_request: Some(n % 2 == 0),
        })
        .collect::<Vec<_>>();
        let reply = |inference_modules| Message::ControlReply {
            id: "inventory".into(),
            active: false,
            accepted: true,
            modules: Vec::new(),
            tool_modules: Vec::new(),
            inference_modules,
            active_task_id: None,
            progress: None,
            stream_state: None,
        };
        let Message::ControlReply {
            inference_modules, ..
        } = decode(&encode(&reply(inventory.clone())).unwrap()).unwrap()
        else {
            panic!("Expected inventory")
        };
        assert_eq!(inference_modules.len(), inventory.len());
        for (actual, expected) in inference_modules.iter().zip(&inventory) {
            assert_eq!(actual.descriptor, expected.descriptor);
            assert_eq!(actual.active, expected.active);
            assert_eq!(actual.availability, expected.availability);
            assert_eq!(actual.routing_rank, expected.routing_rank);
            assert_eq!(actual.queued_requests, expected.queued_requests);
            assert_eq!(actual.processing_request, expected.processing_request);
        }
        let mut legacy = inventory.clone();
        for module in &mut legacy {
            module.queued_requests = None;
            module.processing_request = None;
        }
        let Message::ControlReply {
            inference_modules: legacy,
            ..
        } = decode(&encode(&reply(legacy)).unwrap()).unwrap()
        else {
            panic!("Expected legacy inventory")
        };
        assert!(legacy
            .iter()
            .all(|module| module.queued_requests.is_none() && module.processing_request.is_none()));
        for variant in 0..7 {
            let mut invalid = inventory.clone();
            match variant {
                0 => invalid.push(invalid[0].clone()),
                1 => invalid[0].routing_rank = Some(1_000_001),
                2 => invalid[0].routing_rank = None,
                3 => {
                    let mut next = invalid[0].clone();
                    next.descriptor.version = "2.0.0".into();
                    invalid.push(next);
                }
                4 => invalid[0].descriptor.roles = vec!["shell".into()],
                5 => invalid[0].queued_requests = Some(5),
                6 => invalid[0].processing_request = None,
                _ => unreachable!(),
            }
            assert!(
                encode(&reply(invalid)).is_err(),
                "Accepted variant {variant}"
            );
        }
    }

    #[test]
    fn forged_inference_inventory_rejects_states_conflicts_and_capacity() {
        for variant in 0..7 {
            let mut builder = flatbuffers::FlatBufferBuilder::new();
            let count = match variant {
                3 => 33,
                4 => 129,
                _ => 2,
            };
            let mut entries = Vec::new();
            for n in 0..count {
                let id = builder.create_string(&if variant == 1 {
                    "inference.same".into()
                } else {
                    format!("inference.{n}")
                });
                let version = builder.create_string("1.0.0");
                let role = builder.create_string("solver");
                let roles = builder.create_vector(&[role]);
                let descriptor = fb::ModuleInfo::create(
                    &mut builder,
                    &fb::ModuleInfoArgs {
                        id: Some(id),
                        version: Some(version),
                        roles: Some(roles),
                    },
                );
                entries.push(fb::InferenceModuleInfo::create(
                    &mut builder,
                    &fb::InferenceModuleInfoArgs {
                        descriptor: Some(descriptor),
                        active: variant != 4,
                        availability: if variant == 0 {
                            fb::ToolAvailability(99)
                        } else {
                            fb::ToolAvailability::Unknown
                        },
                        routing_rank: if variant == 2 { None } else { Some(0) },
                        queued_requests: match variant {
                            5 => Some(5),
                            6 => Some(0),
                            _ => None,
                        },
                        processing_request: if variant == 5 { Some(false) } else { None },
                    },
                ));
            }
            let entries = builder.create_vector(&entries);
            let response = fb::ControlResponse::create(
                &mut builder,
                &fb::ControlResponseArgs {
                    inference_modules: Some(entries),
                    ..Default::default()
                },
            );
            let id = builder.create_string("forged-inference-inventory");
            let root = fb::Envelope::create(
                &mut builder,
                &fb::EnvelopeArgs {
                    version: 1,
                    request_id: Some(id),
                    kind: fb::MessageKind::ControlResponse,
                    control_response: Some(response),
                    ..Default::default()
                },
            );
            builder.finish(root, Some("COGF"));
            assert!(
                decode(builder.finished_data()).is_err(),
                "Accepted forged variant {variant}"
            );
        }
    }

    #[test]
    fn typed_tool_inventory_preserves_states_and_rejects_invalid_registries() {
        use crate::fabric::{
            tools::{Descriptor, ModuleStatus},
            Availability,
        };
        let states = [
            Availability::Unknown,
            Availability::Connected,
            Availability::InUse,
            Availability::Closed,
            Availability::Expired,
            Availability::Exhausted,
        ];
        let inventory: Vec<_> = states
            .into_iter()
            .enumerate()
            .map(|(n, availability)| ModuleStatus {
                descriptor: Descriptor {
                    id: format!("math.{n}"),
                    version: "1.0.0".into(),
                    capability: "math.evaluate".into(),
                },
                active: true,
                availability,
                routing_rank: Some(n as u32),
            })
            .collect();
        let reply = |tool_modules| Message::ControlReply {
            id: "tools".into(),
            active: false,
            accepted: true,
            modules: Vec::new(),
            tool_modules,
            inference_modules: Vec::new(),
            active_task_id: None,
            progress: None,
            stream_state: None,
        };
        let Message::ControlReply { tool_modules, .. } =
            decode(&encode(&reply(inventory.clone())).unwrap()).unwrap()
        else {
            panic!("Expected inventory")
        };
        for (actual, expected) in tool_modules.iter().zip(&inventory) {
            assert_eq!(actual.descriptor, expected.descriptor);
            assert_eq!(actual.availability, expected.availability);
            assert_eq!(actual.routing_rank, expected.routing_rank);
            assert_eq!(actual.active, expected.active);
        }
        for variant in 0..7 {
            let mut invalid = inventory.clone();
            match variant {
                0 => invalid.push(invalid[0].clone()),
                1 => invalid[0].routing_rank = Some(1_000_001),
                2 => invalid[0].descriptor.capability = "shell.execute".into(),
                3 => {
                    let mut next = invalid[0].clone();
                    next.descriptor.version = "2.0.0".into();
                    invalid.push(next);
                }
                4 | 5 => {
                    invalid = (0..if variant == 4 { 33 } else { 129 })
                        .map(|n| {
                            let mut module = inventory[0].clone();
                            module.descriptor.id = format!("math.{n}");
                            module.active = variant == 4;
                            module
                        })
                        .collect();
                }
                6 => invalid[0].routing_rank = None,
                _ => unreachable!(),
            }
            assert!(
                encode(&reply(invalid)).is_err(),
                "Accepted variant {variant}"
            );
        }
    }

    #[test]
    fn untrusted_tool_inventory_rejects_unknown_availability() {
        let mut builder = flatbuffers::FlatBufferBuilder::new();
        let args = fb::ToolModuleInfoArgs {
            id: Some(builder.create_string("math.remote")),
            version: Some(builder.create_string("1.0.0")),
            capability: Some(builder.create_string("math.evaluate")),
            availability: fb::ToolAvailability(99),
            ..Default::default()
        };
        let module = fb::ToolModuleInfo::create(&mut builder, &args);
        let modules = builder.create_vector(&[module]);
        let response = fb::ControlResponse::create(
            &mut builder,
            &fb::ControlResponseArgs {
                accepted: true,
                tool_modules: Some(modules),
                ..Default::default()
            },
        );
        let id = builder.create_string("forged-tool-state");
        let envelope = fb::Envelope::create(
            &mut builder,
            &fb::EnvelopeArgs {
                version: 1,
                request_id: Some(id),
                kind: fb::MessageKind::ControlResponse,
                control_response: Some(response),
                ..Default::default()
            },
        );
        builder.finish(envelope, Some("COGF"));
        assert!(decode(builder.finished_data()).is_err());
    }

    #[test]
    fn forged_tool_inventories_fail_decoder_registry_validation() {
        for variant in 0..7 {
            let mut builder = flatbuffers::FlatBufferBuilder::new();
            let count = match variant {
                4 => 33,
                5 => 129,
                _ => 2,
            };
            let mut entries = Vec::new();
            for n in 0..count {
                let same_id = matches!(variant, 0..=2);
                let id = if same_id {
                    "tool.same".into()
                } else {
                    format!("tool.{n}")
                };
                let args = fb::ToolModuleInfoArgs {
                    id: Some(builder.create_string(&id)),
                    version: Some(builder.create_string(if same_id && variant != 0 && n == 1 {
                        "2.0.0"
                    } else {
                        "1.0.0"
                    })),
                    capability: Some(builder.create_string(if variant == 2 && n == 1 {
                        "sql.query"
                    } else {
                        "math.evaluate"
                    })),
                    active: variant != 2 && variant != 5,
                    routing_rank: if variant == 6 && n == 0 {
                        None
                    } else {
                        Some(if variant == 3 { 1_000_001 } else { 0 })
                    },
                    ..Default::default()
                };
                entries.push(fb::ToolModuleInfo::create(&mut builder, &args));
            }
            let entries = builder.create_vector(&entries);
            let response = fb::ControlResponse::create(
                &mut builder,
                &fb::ControlResponseArgs {
                    tool_modules: Some(entries),
                    ..Default::default()
                },
            );
            let id = builder.create_string("forged-registry");
            let root = fb::Envelope::create(
                &mut builder,
                &fb::EnvelopeArgs {
                    version: 1,
                    request_id: Some(id),
                    kind: fb::MessageKind::ControlResponse,
                    control_response: Some(response),
                    ..Default::default()
                },
            );
            builder.finish(root, Some("COGF"));
            assert!(
                decode(builder.finished_data()).is_err(),
                "Accepted forged variant {variant}"
            );
        }
    }

    #[test]
    fn shared_tool_strings_are_bounded_before_inventory_copying() {
        for variant in 0..6 {
            let copies = if variant < 3 { 8 } else { 128 };
            let field = variant % 3;
            let mut builder = flatbuffers::FlatBufferBuilder::new();
            let oversized = "x".repeat(64_000);
            let id = builder.create_string(if field == 0 {
                &oversized
            } else {
                "math.remote"
            });
            let version = builder.create_string(if field == 1 { &oversized } else { "1.0.0" });
            let capability = builder.create_string(if field == 2 {
                &oversized
            } else {
                "math.evaluate"
            });
            let module = fb::ToolModuleInfo::create(
                &mut builder,
                &fb::ToolModuleInfoArgs {
                    id: Some(id),
                    version: Some(version),
                    capability: Some(capability),
                    ..Default::default()
                },
            );
            let modules = builder.create_vector(&vec![module; copies]);
            let response = fb::ControlResponse::create(
                &mut builder,
                &fb::ControlResponseArgs {
                    tool_modules: Some(modules),
                    ..Default::default()
                },
            );
            let correlation = builder.create_string("shared-string-attack");
            let root = fb::Envelope::create(
                &mut builder,
                &fb::EnvelopeArgs {
                    version: 1,
                    request_id: Some(correlation),
                    kind: fb::MessageKind::ControlResponse,
                    control_response: Some(response),
                    ..Default::default()
                },
            );
            builder.finish(root, Some("COGF"));
            assert!(builder.finished_data().len() < MAX_FRAME);
            let error = decode(builder.finished_data()).unwrap_err().to_string();
            let expected = if copies == 8 {
                "tool field bounds"
            } else {
                "Invalid FlatBuffers message"
            };
            assert!(error.contains(expected), "{error}");
        }
    }
    #[test]
    fn targeted_controls_require_identity_and_preserve_progress_frames() {
        let task = Uuid::new_v4().to_string();
        for action in [
            ControlAction::TaskProgress,
            ControlAction::CancelTask,
            ControlAction::SubscribeProgress,
        ] {
            let message = Message::Control {
                id: "control".into(),
                action,
                task_id: Some(task.clone()),
                after: 0,
            };
            assert!(
                matches!(decode(&encode(&message).unwrap()).unwrap(),Message::Control{task_id:Some(identity),..} if identity==task)
            );
            assert!(encode(&Message::Control {
                id: "control".into(),
                action,
                task_id: None,
                after: 0
            })
            .is_err());
        }
        assert!(encode(&Message::Control {
            id: "c".into(),
            action: ControlAction::Status,
            task_id: Some(task.clone()),
            after: 0
        })
        .is_err());
        assert!(encode(&Message::Control {
            id: "c".into(),
            action: ControlAction::CancelTask,
            task_id: Some(task.clone()),
            after: 1
        })
        .is_err());
        let event = crate::events::Progress::from_audit(
            7,
            &task,
            "model_dispatch",
            "noesis",
            &serde_json::json!({"role":"solver","call":1}),
        )
        .unwrap()
        .unwrap();
        let reply = Message::ControlReply {
            stream_state: Some("update".into()),
            id: "c".into(),
            active: true,
            accepted: true,
            modules: Vec::new(),
            tool_modules: Vec::new(),
            inference_modules: Vec::new(),
            active_task_id: Some(task.clone()),
            progress: Some((
                task.clone(),
                crate::events::ProgressPage {
                    cursor: 8,
                    more: false,
                    events: vec![event.clone()],
                },
            )),
        };
        let Message::ControlReply {
            progress: Some((identity, page)),
            ..
        } = decode(&encode(&reply).unwrap()).unwrap()
        else {
            panic!("Expected progress")
        };
        assert_eq!(identity, task);
        assert_eq!(page.cursor, 8);
        assert_eq!(page.events[0].model_calls, Some(1));
        let mut invalid = page.clone();
        invalid.cursor = 6;
        assert!(validate_page(&task, &invalid).is_err());
        invalid = page;
        invalid.events.push(event);
        assert!(validate_page(&task, &invalid).is_err());
        assert!(validate_page(&Uuid::new_v4().to_string(), &invalid).is_err());
    }
    #[test]
    fn stream_states_require_pages_and_known_values() {
        assert!(validate_stream(Some("update"), false).is_err());
        assert!(validate_stream(Some("success"), true).is_err());
        for state in ["update", "complete", "timeout"] {
            assert!(validate_stream(Some(state), true).is_ok());
        }
        assert!(validate_stream(None, false).is_ok());
        let task = Uuid::new_v4().to_string();
        let request = Message::Control {
            id: "watch".into(),
            action: ControlAction::SubscribeProgress,
            task_id: Some(task),
            after: 42,
        };
        assert!(matches!(
            decode(&encode(&request).unwrap()).unwrap(),
            Message::Control {
                action: ControlAction::SubscribeProgress,
                after: 42,
                ..
            }
        ));
    }
    #[test]
    fn nested_progress_frames_are_verified_before_access() {
        let mut builder = flatbuffers::FlatBufferBuilder::new();
        let bytes = builder.create_vector(b"garbage");
        let frame =
            fb::ProgressFrame::create(&mut builder, &fb::ProgressFrameArgs { data: Some(bytes) });
        let events = builder.create_vector(&[frame]);
        let task = builder.create_string(&Uuid::new_v4().to_string());
        let page = fb::ProgressPage::create(
            &mut builder,
            &fb::ProgressPageArgs {
                task_id: Some(task),
                cursor: 1,
                more: false,
                events: Some(events),
            },
        );
        let response = fb::ControlResponse::create(
            &mut builder,
            &fb::ControlResponseArgs {
                accepted: true,
                progress: Some(page),
                ..Default::default()
            },
        );
        let id = builder.create_string("control");
        let envelope = fb::Envelope::create(
            &mut builder,
            &fb::EnvelopeArgs {
                request_id: Some(id),
                kind: fb::MessageKind::ControlResponse,
                control_response: Some(response),
                ..Default::default()
            },
        );
        builder.finish(envelope, Some("COGF"));
        assert!(decode(builder.finished_data()).is_err());
    }

    #[test]
    fn controls_are_typed_and_ambiguous_envelopes_fail() {
        for action in [
            ControlAction::Status,
            ControlAction::CancelActive,
            ControlAction::Stop,
            ControlAction::Modules,
            ControlAction::ToolModules,
            ControlAction::InferenceModules,
        ] {
            let message = Message::Control {
                id: "control".into(),
                action,
                task_id: None,
                after: 0,
            };
            assert!(
                matches!(decode(&encode(&message).unwrap()).unwrap(), Message::Control { action: decoded, .. } if decoded == action)
            );
        }
        let mut builder = flatbuffers::FlatBufferBuilder::new();
        let id = builder.create_string("invalid");
        let control = fb::ControlRequest::create(
            &mut builder,
            &fb::ControlRequestArgs {
                action: fb::ControlAction(255),
                ..Default::default()
            },
        );
        let envelope = fb::Envelope::create(
            &mut builder,
            &fb::EnvelopeArgs {
                request_id: Some(id),
                kind: fb::MessageKind::Control,
                control: Some(control),
                ..Default::default()
            },
        );
        builder.finish(envelope, Some("COGF"));
        assert!(decode(builder.finished_data()).is_err());
        builder.reset();
        let id = builder.create_string("ambiguous");
        let control = fb::ControlRequest::create(&mut builder, &fb::ControlRequestArgs::default());
        let detail = builder.create_string("error");
        let error = fb::ProtocolError::create(
            &mut builder,
            &fb::ProtocolErrorArgs {
                message: Some(detail),
            },
        );
        let envelope = fb::Envelope::create(
            &mut builder,
            &fb::EnvelopeArgs {
                request_id: Some(id),
                kind: fb::MessageKind::Control,
                control: Some(control),
                error: Some(error),
                ..Default::default()
            },
        );
        builder.finish(envelope, Some("COGF"));
        assert!(decode(builder.finished_data()).is_err());
    }
    #[test]
    fn conversation_project_and_explanation_options_roundtrip() {
        let reference = uuid::Uuid::new_v4().to_string();
        let mut message = new_request("Explain previous result".into(), "standard".into());
        if let Message::Ask {
            conversation_ref,
            project_ref,
            explain,
            ..
        } = &mut message
        {
            *conversation_ref = Some(reference.clone());
            *project_ref = Some("demo@3".into());
            *explain = true;
        }
        assert!(
            matches!(decode(&encode(&message).unwrap()).unwrap(),Message::Ask{conversation_ref:Some(id),project_ref:Some(project),explain:true,..} if id==reference && project=="demo@3")
        );
    }

    #[test]
    fn project_selection_is_optional_compatible_and_exactly_validated() {
        // Older v1 senders omit the additive field and decode to no profile selection.
        let legacy = new_request("Explain previous result".into(), "standard".into());
        assert!(matches!(
            decode(&encode(&legacy).unwrap()).unwrap(),
            Message::Ask {
                project_ref: None,
                ..
            }
        ));

        for invalid in [
            "demo",
            "demo@latest",
            "demo@3@extra",
            "../demo@3",
            "demo@01.2.3",
        ] {
            let mut message = new_request("Explain previous result".into(), "standard".into());
            if let Message::Ask { project_ref, .. } = &mut message {
                *project_ref = Some(invalid.into());
            }
            assert!(
                encode(&message).is_err(),
                "accepted invalid selection {invalid:?}"
            );
        }
    }

    #[test]
    fn reply_preserves_optional_metrics_and_legacy_v1_defaults() {
        let outcome = Outcome {
            task_id: "task".into(),
            answer: "candidate".into(),
            status: "unverified".into(),
            calls: 2,
            cycles: 1,
            elapsed_ms: 3.0,
            evidence: vec![],
            skills: vec![],
            stop_reason: "unverified".into(),
            resources: crate::reasoning::Resources {
                calls: 2,
                cycles: 1,
                reserved_output_tokens: 512,
                prompt_bytes: 200,
                input_tokens: Some(20),
                output_tokens: None,
                inference_ms: 2.0,
                queue_wait_ms: Some(0.5),
                process_rss_bytes: Some(4096),
                process_lifetime_peak_rss_bytes: Some(8192),
                tool_calls: 1,
            },
        };
        let reply = Message::Reply {
            id: "request".into(),
            outcome,
        };
        let Message::Reply { outcome, .. } = decode(&encode(&reply).unwrap()).unwrap() else {
            panic!("Expected reply")
        };
        assert_eq!(outcome.resources.input_tokens, Some(20));
        assert_eq!(outcome.resources.output_tokens, None);
        assert_eq!(outcome.resources.queue_wait_ms, Some(0.5));
        assert_eq!(outcome.resources.process_rss_bytes, Some(4096));
        assert_eq!(
            outcome.resources.process_lifetime_peak_rss_bytes,
            Some(8192)
        );
        assert_eq!(outcome.resources.reserved_output_tokens, 512);
        let mut invalid = outcome.clone();
        invalid.resources.queue_wait_ms = Some(f64::NAN);
        assert!(decode(
            &encode(&Message::Reply {
                id: "invalid".into(),
                outcome: invalid
            })
            .unwrap()
        )
        .is_err());
        let mut builder = flatbuffers::FlatBufferBuilder::new();
        let id = builder.create_string("request");
        let task = builder.create_string("task");
        let answer = builder.create_string("legacy");
        let status = builder.create_string("completed");
        let response = fb::AskResponse::create(
            &mut builder,
            &fb::AskResponseArgs {
                task_id: Some(task),
                answer: Some(answer),
                status: Some(status),
                ..Default::default()
            },
        );
        let envelope = fb::Envelope::create(
            &mut builder,
            &fb::EnvelopeArgs {
                version: 1,
                request_id: Some(id),
                kind: fb::MessageKind::Response,
                response: Some(response),
                ..Default::default()
            },
        );
        builder.finish(envelope, Some("COGF"));
        let Message::Reply { outcome, .. } = decode(builder.finished_data()).unwrap() else {
            panic!("Expected legacy reply")
        };
        assert_eq!(outcome.answer, "legacy");
        assert_eq!(outcome.resources.queue_wait_ms, None);
        assert_eq!(outcome.resources.process_rss_bytes, None);
        assert_eq!(outcome.resources.process_lifetime_peak_rss_bytes, None);
        assert_eq!(outcome.resources.input_tokens, None);
        assert_eq!(outcome.stop_reason, "");
    }

    #[test]
    fn discovery_roundtrips_and_legacy_controls_have_no_modules() {
        let reply = Message::ControlReply {
            active_task_id: None,
            stream_state: None,
            progress: None,
            id: "discovery".into(),
            active: false,
            accepted: true,
            modules: vec![crate::fabric::ModuleDescriptor {
                id: "inference.local".into(),
                version: "1.0.0".into(),
                roles: vec!["solver".into()],
            }],
            tool_modules: Vec::new(),
            inference_modules: Vec::new(),
        };
        let Message::ControlReply { modules, .. } = decode(&encode(&reply).unwrap()).unwrap()
        else {
            panic!("Expected control response")
        };
        assert_eq!(modules[0].id, "inference.local");
        let mut builder = flatbuffers::FlatBufferBuilder::new();
        let id = builder.create_string("legacy");
        let response = fb::ControlResponse::create(
            &mut builder,
            &fb::ControlResponseArgs {
                active: false,
                accepted: true,
                ..Default::default()
            },
        );
        let envelope = fb::Envelope::create(
            &mut builder,
            &fb::EnvelopeArgs {
                request_id: Some(id),
                kind: fb::MessageKind::ControlResponse,
                control_response: Some(response),
                ..Default::default()
            },
        );
        builder.finish(envelope, Some("COGF"));
        assert!(
            matches!(decode(builder.finished_data()).unwrap(),Message::ControlReply { modules, tool_modules, inference_modules, active_task_id:None, progress:None, .. } if modules.is_empty() && tool_modules.is_empty() && inference_modules.is_empty())
        );
    }
    #[test]
    fn typed_round_trip() {
        let message = new_request("calc: 7 * 6".into(), "fast".into());
        let bytes = encode(&message).unwrap();
        assert!(
            matches!(decode(&bytes).unwrap(), Message::Ask { query, .. } if query == "calc: 7 * 6")
        );
    }
    #[test]
    fn reject_garbage() {
        assert!(decode(b"not a valid message").is_err());
    }
    #[test]
    fn reject_oversized() {
        assert!(decode(&vec![0; MAX_FRAME + 1]).is_err());
    }
}
