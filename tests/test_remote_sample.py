"""HTTP sampling must reject full downloads and honor its transfer budget."""
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("audit_remote_sample", Path(__file__).resolve().parents[1] / "scripts/audit_remote_sample.py")
REMOTE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REMOTE)


class Response(io.BytesIO):
    def __init__(self, data=b"", status=200, headers=None):
        super().__init__(data)
        self.status, self.headers = status, headers or {}


class RangeReaderTests(unittest.TestCase):
    def test_bounded_zip_style_seeks_use_ranges_and_object_identity(self):
        data = b"0123456789"
        calls = []

        def open_request(request, timeout):
            calls.append(request)
            if request.get_method() == "HEAD":
                return Response(headers={"Content-Length": str(len(data)), "ETag": '"version1"'})
            start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            self.assertEqual(request.get_header("If-match"), '"version1"')
            return Response(data[start:end+1], 206, {"Content-Range": f"bytes {start}-{end}/{len(data)}"})

        with patch.object(REMOTE.urllib.request, "urlopen", side_effect=open_request):
            reader = REMOTE.RangeReader("https://example.org/data.zip", max_bytes=6)
            reader.seek(-3, 2)
            self.assertEqual(reader.read(), b"789")
            reader.seek(1)
            self.assertEqual(reader.read(3), b"123")
            with self.assertRaisesRegex(ValueError, "budget"):
                reader.read(1)
            self.assertEqual(reader.received, 6)
            self.assertEqual(len(calls), 3)

    def test_server_ignoring_ranges_is_rejected_before_reading_body(self):
        body = Response(b"whole archive", 200, {"Content-Length": "1000000000"})
        with patch.object(REMOTE.urllib.request, "urlopen", side_effect=[
            Response(headers={"Content-Length": "1000000000"}), body,
        ]), patch.object(body, "read", side_effect=AssertionError("Must not read full response")):
            reader = REMOTE.RangeReader("https://example.org/data.zip")
            with self.assertRaisesRegex(ValueError, "range"):
                reader.read(10)

    def test_wrong_range_response_is_rejected(self):
        with patch.object(REMOTE.urllib.request, "urlopen", side_effect=[
            Response(headers={"Content-Length": "10"}),
            Response(b"01", 206, {"Content-Range": "bytes 5-6/10"}),
        ]):
            reader = REMOTE.RangeReader("https://example.org/data.zip")
            with self.assertRaisesRegex(ValueError, "range"):
                reader.read(2)


if __name__ == "__main__":
    unittest.main()
