//! Strict typed contract for the trainable 4x4 Noesis Solver artifact.
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use std::collections::VecDeque;

pub(crate) const CELLS: usize = 16;
pub(crate) const OBSERVATION_WIDTH: usize = 6;
pub(crate) const CANDIDATE_WIDTH: usize = 2;
pub(crate) const OUTPUT_WIDTH: usize = 5;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Maze4x4 {
    walls: Vec<usize>,
    start: usize,
    goal: usize,
}

impl Maze4x4 {
    pub(crate) fn from_query(query: &str) -> Result<Option<Self>> {
        let Some(raw) = query.strip_prefix("maze4x4:") else {
            return Ok(None);
        };
        ensure!(raw.len() <= 2048, "Maze task exceeds its input byte limit");
        let maze: Self = serde_json::from_str(raw)?;
        ensure!(
            maze.walls.len() <= CELLS - 2 && maze.start < CELLS && maze.goal < CELLS,
            "Maze task dimensions are invalid"
        );
        let mut walls = [false; CELLS];
        for wall in &maze.walls {
            ensure!(
                *wall < CELLS && !walls[*wall],
                "Maze wall index is invalid or duplicated"
            );
            walls[*wall] = true;
        }
        ensure!(
            !walls[maze.start] && !walls[maze.goal],
            "Maze start and goal must be open"
        );
        ensure!(
            maze.distances_from_goal(&walls)[maze.start].is_some(),
            "Maze capability accepts only reachable goals"
        );
        Ok(Some(maze))
    }

    pub(crate) fn model_inputs(&self) -> (Vec<f32>, Vec<u8>) {
        let mut walls = [false; CELLS];
        for wall in &self.walls {
            walls[*wall] = true;
        }
        let mut observation = Vec::with_capacity(CELLS * OBSERVATION_WIDTH);
        let mut mask = vec![0_u8; CELLS * CELLS];
        for cell in 0..CELLS {
            let neighbors = Self::neighbors(cell);
            let open_neighbors = neighbors
                .iter()
                .filter(|neighbor| !walls[**neighbor] && !walls[cell])
                .count();
            observation.extend([
                (cell / 4) as f32 / 3.0,
                (cell % 4) as f32 / 3.0,
                f32::from(!walls[cell]),
                f32::from(cell == self.start),
                f32::from(cell == self.goal),
                open_neighbors as f32 / 4.0,
            ]);
            mask[cell * CELLS + cell] = 1;
            if !walls[cell] {
                for neighbor in neighbors {
                    if !walls[neighbor] {
                        mask[cell * CELLS + neighbor] = 1;
                    }
                }
            }
        }
        (observation, mask)
    }

    pub(crate) fn decode_actions(&self, logits: &[f32]) -> Result<Vec<usize>> {
        ensure!(
            logits.len() == CELLS * OUTPUT_WIDTH && logits.iter().all(|value| value.is_finite()),
            "Maze Solver logits do not match the v1 action schema"
        );
        let mut walls = [false; CELLS];
        for wall in &self.walls {
            walls[*wall] = true;
        }
        let mut path = vec![self.start];
        let mut current = self.start;
        for _ in 0..CELLS {
            if current == self.goal {
                return Ok(path);
            }
            let row = &logits[current * OUTPUT_WIDTH..(current + 1) * OUTPUT_WIDTH];
            let action = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(index, _)| index)
                .context("Maze Solver action row is empty")?;
            let Some(next) = Self::move_in_direction(current, action) else {
                bail!("Maze Solver selected a boundary action")
            };
            if walls[next] || path.contains(&next) {
                bail!("Maze Solver selected a wall or repeated cell")
            }
            path.push(next);
            current = next;
        }
        bail!("Maze Solver did not reach the goal within the cell bound")
    }

    pub(crate) fn check(&self, path: &[usize]) -> Result<()> {
        let mut walls = [false; CELLS];
        for wall in &self.walls {
            walls[*wall] = true;
        }
        let distances = self.distances_from_goal(&walls);
        let shortest = distances[self.start].context("Validated maze lost reachability")?;
        ensure!(
            path.len() == shortest + 1
                && path.first() == Some(&self.start)
                && path.last() == Some(&self.goal)
                && path.iter().all(|cell| *cell < CELLS && !walls[*cell]),
            "Maze Solver proposal is not a shortest route"
        );
        for pair in path.windows(2) {
            ensure!(
                Self::neighbors(pair[0]).contains(&pair[1]),
                "Maze Solver proposal contains a non-adjacent move"
            );
        }
        Ok(())
    }

    fn distances_from_goal(&self, walls: &[bool; CELLS]) -> [Option<usize>; CELLS] {
        let mut distances = [None; CELLS];
        let mut queue = VecDeque::from([self.goal]);
        distances[self.goal] = Some(0);
        while let Some(cell) = queue.pop_front() {
            let distance = distances[cell].expect("queued maze cells have distances") + 1;
            for neighbor in Self::neighbors(cell) {
                if !walls[neighbor] && distances[neighbor].is_none() {
                    distances[neighbor] = Some(distance);
                    queue.push_back(neighbor);
                }
            }
        }
        distances
    }

    fn neighbors(cell: usize) -> Vec<usize> {
        (0..4)
            .filter_map(|direction| Self::move_in_direction(cell, direction))
            .collect()
    }

    fn move_in_direction(cell: usize, direction: usize) -> Option<usize> {
        let row = cell / 4;
        let col = cell % 4;
        match direction {
            0 if row > 0 => Some(cell - 4),
            1 if col < 3 => Some(cell + 1),
            2 if row < 3 => Some(cell + 4),
            3 if col > 0 => Some(cell - 1),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_maze_encodes_training_schema_and_checks_shortest_paths() {
        let maze = Maze4x4::from_query(r#"maze4x4:{"walls":[1,5,9],"start":0,"goal":3}"#)
            .unwrap()
            .unwrap();
        let (observation, mask) = maze.model_inputs();
        assert_eq!(observation.len(), CELLS * OBSERVATION_WIDTH);
        assert_eq!(mask.len(), CELLS * CELLS);
        assert_eq!(mask[0], 1);
        assert_eq!(mask[1], 0);
        maze.check(&[0, 4, 8, 12, 13, 14, 10, 6, 2, 3]).unwrap();
        maze.check(&[0, 4, 8, 12, 13, 14, 10, 6, 2, 3, 2, 3])
            .unwrap_err();
        let mut logits = vec![-1.0; CELLS * OUTPUT_WIDTH];
        for (cell, action) in [
            (0, 2),
            (4, 2),
            (8, 2),
            (12, 1),
            (13, 1),
            (14, 0),
            (10, 0),
            (6, 0),
            (2, 1),
        ] {
            logits[cell * OUTPUT_WIDTH + action] = 1.0;
        }
        assert_eq!(
            maze.decode_actions(&logits).unwrap(),
            [0, 4, 8, 12, 13, 14, 10, 6, 2, 3]
        );
    }

    #[test]
    fn rejects_unknown_duplicate_or_unreachable_maze_data() {
        assert!(Maze4x4::from_query(r#"maze4x4:{"walls":[1,1],"start":0,"goal":3}"#).is_err());
        assert!(Maze4x4::from_query(r#"maze4x4:{"walls":[1],"start":1,"goal":3}"#).is_err());
        assert!(Maze4x4::from_query(
            r#"maze4x4:{"walls":[1,2,4,5,6,8,9,10,12,13,14],"start":0,"goal":3}"#
        )
        .is_err());
        assert!(
            Maze4x4::from_query(r#"maze4x4:{"walls":[],"start":0,"goal":15,"extra":true}"#)
                .is_err()
        );
    }
}
