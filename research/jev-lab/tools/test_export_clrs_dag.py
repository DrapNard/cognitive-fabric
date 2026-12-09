import io
import struct
import unittest

import export_clrs_dag as exporter


class ExporterTests(unittest.TestCase):
    def test_crc32c_uses_castagnoli_polynomial(self):
        self.assertEqual(exporter.crc32c(b"123456789"), 0xE3069283)

    def test_tfrecord_checks_length_and_data_crc(self):
        payload = b"\x0a\x00"
        length = struct.pack("<Q", len(payload))
        framed = length + struct.pack("<I", exporter.masked_crc(length))
        framed += payload + struct.pack("<I", exporter.masked_crc(payload))
        self.assertEqual(list(exporter.tfrecord_records(io.BytesIO(framed))), [payload])
        corrupted = framed[:-1] + bytes([framed[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "data checksum"):
            list(exporter.tfrecord_records(io.BytesIO(corrupted)))

    def test_rejects_malformed_varint(self):
        with self.assertRaisesRegex(ValueError, "varint"):
            exporter.read_varint(b"\x80", 0)


if __name__ == "__main__":
    unittest.main()
