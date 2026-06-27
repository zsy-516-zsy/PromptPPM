'''LLM generation for entity recognition.'''
import json, logging, requests
from typing import Any, Dict, List, Optional, Tuple
from promptppm.config import PipelineConfig
from promptppm.recognition.templates import RECOGNITION_PROMPT, RECOGNITION_PROMPT_NO_EXAMPLES, TOPIC_IDENTIFICATION_PROMPT
logger = logging.getLogger(__name__)

class OllamaClient:
    def __init__(self, base_url='http://{ollama_host}:11434', timeout=120):
        self._base_url = base_url.rstrip('/')
        self._timeout = timeout
    def generate(self, prompt, model):
        try:
            resp = requests.post(f'{self._base_url}/api/generate', json={'model': model, 'prompt': prompt, 'stream': False}, timeout=self._timeout)
            resp.raise_for_status()
            return resp.json().get('response', '')
        except requests.RequestException as e:
            logger.error('Ollama request failed: %s', e)
            return None

class TopicDetector:
    def __init__(self, client):
        self._client = client
    def detect(self, text, model):
        result = self._client.generate(TOPIC_IDENTIFICATION_PROMPT.format(text=text), model)
        return (result or 'Other').strip().rstrip('.')

class RAGGenerator:
    def __init__(self, client):
        self._client = client
    def generate(self, text, examples, model):
        return self._client.generate(RECOGNITION_PROMPT.format(examples=examples, text=text), model)
    def generate_no_examples(self, text, model):
        return self._client.generate(RECOGNITION_PROMPT_NO_EXAMPLES.format(text=text), model)

def parse_entity_json(text):
    if not text:
        return None
    text = text.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[-1]
        text = text.rsplit('```', 1)[0].strip()
    for fix in [lambda t: json.loads(t), lambda t: json.loads(t.replace("'", '"'))]:
        try:
            return fix(text)
        except json.JSONDecodeError:
            pass
    logger.warning('Failed to parse entity JSON')
    return None




