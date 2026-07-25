import unittest

from web_ui import progress_records


class OneByteAtATimeStream:
    """Model a pipe that only has one flushed byte available per read."""

    def __init__(self, value: bytes) -> None:
        self._value = value
        self._position = 0

    def read(self, size: int) -> bytes:
        if size != 1:
            raise AssertionError("progress reader must not wait for a full buffer")
        if self._position == len(self._value):
            return b""
        result = self._value[self._position : self._position + 1]
        self._position += 1
        return result


class ProgressRecordsTests(unittest.TestCase):
    def test_streams_newline_and_carriage_return_updates(self) -> None:
        stream = OneByteAtATimeStream(b"Settings\nAttempt 1\rAttempt 2\r\nDone")

        self.assertEqual(
            list(progress_records(stream)),
            ["Settings", "Attempt 1", "Attempt 2", "Done"],
        )


if __name__ == "__main__":
    unittest.main()
