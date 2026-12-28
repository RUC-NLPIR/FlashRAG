import random
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

from flashrag.dataset import Dataset


class TestDatasetParquet(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.parquet"
        buffer = BytesIO()
        Image.new("RGB", (2, 3)).save(buffer, format="PNG")
        self.png = buffer.getvalue()

    def load(self, images, **kwargs):
        table = pa.table({"id": list(range(len(images))), "image": images})
        pq.write_table(table, self.path)
        return Dataset(config={"dataset_name": "test"}, dataset_path=str(self.path), **kwargs)

    def test_prefix_only_decodes_selected_images(self):
        dataset = self.load([self.png, b"invalid"], sample_num=1)
        self.assertEqual(dataset.id, [0])
        self.assertEqual(dataset[0].image.size, (2, 3))

    def test_zero_samples_decodes_no_images(self):
        self.assertEqual(len(self.load([b"invalid"], sample_num=0)), 0)

    def test_selected_image_still_reports_decode_errors(self):
        with self.assertRaises(UnidentifiedImageError):
            self.load([b"invalid", self.png], sample_num=1)

    def test_random_sampling_preserves_order_without_decoding_other_images(self):
        self.addCleanup(random.setstate, random.getstate())
        random.seed(42)
        expected = random.sample(list(range(6)), 2)
        images = [self.png if i in expected else b"invalid" for i in range(6)]
        random.seed(42)
        dataset = self.load(images, sample_num=2, random_sample=True)
        self.assertEqual(dataset.id, expected)
