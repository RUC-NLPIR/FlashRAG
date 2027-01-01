import unittest

from openai import AsyncAzureOpenAI

from flashrag.generator.openai_generator import OpenaiGenerator


class TestAzureGeneratorReuse(unittest.TestCase):
    def config(self):
        return {
            "generator_model": "gpt-4o",
            "generator_batch_size": 2,
            "generation_params": {"max_tokens": 32},
            "openai_setting": {
                "api_type": "azure",
                "api_key": "test-key",
                "azure_endpoint": "https://example.openai.azure.com",
                "api_version": "2024-06-01",
            },
        }

    def test_reusing_azure_config_keeps_azure_client(self):
        config = self.config()
        first = OpenaiGenerator(config)
        self.assertIsInstance(first.client, AsyncAzureOpenAI)
        second = OpenaiGenerator(config)
        self.assertIsInstance(second.client, AsyncAzureOpenAI)
        self.assertIn("example.openai.azure.com", str(second.client.base_url))


if __name__ == "__main__":
    unittest.main()
