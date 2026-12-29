import unittest
from unittest.mock import patch

import numpy as np

from flashrag.retriever.encoder import Encoder


class TestEncoderSingleQuery(unittest.TestCase):
    def test_long_string_is_encoded_as_one_query(self):
        with patch("flashrag.retriever.encoder.load_model", return_value=(None, None)):
            encoder = Encoder("e5", None, "mean", 128, silent=True)
        query = "Given the history of the European Union, which of its member states joined last?"

        def batch_encode(queries, is_query):
            queries = [queries] if isinstance(queries, str) else queries
            return np.array([[len(q)] for q in queries], dtype="float32")

        with patch.object(encoder, "single_batch_encode", side_effect=batch_encode):
            np.testing.assert_array_equal(encoder.encode(query), [[len(query)]])
            np.testing.assert_array_equal(encoder.encode(query), encoder.encode([query]))


if __name__ == "__main__":
    unittest.main()
