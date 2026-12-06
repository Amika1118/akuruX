import unittest

from validation import validate_payload


class ValidatePayloadTests(unittest.TestCase):
    def test_accepts_valid_records_and_null_values(self):
        payload = {
            "records": [
                {"day": 1, "values": {"කැකුළු හාල්": 2.5, "පරිප්පු": None}}
            ]
        }

        self.assertIs(validate_payload(payload), payload)

    def test_rejects_invalid_day(self):
        with self.assertRaisesRegex(ValueError, "day must be an integer"):
            validate_payload({"records": [{"day": 1.5, "values": {}}]})

    def test_rejects_non_numeric_values(self):
        with self.assertRaisesRegex(ValueError, "finite number or null"):
            validate_payload({"records": [{"day": 1, "values": {"Rice": "2"}}]})

    def test_rejects_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "finite number or null"):
            validate_payload({"records": [{"day": 1, "values": {"Rice": float("nan")}}]})


if __name__ == "__main__":
    unittest.main()
