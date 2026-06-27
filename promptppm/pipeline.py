'''Main pipeline orchestrator for PromptPPM.'''
import json, logging
from typing import Any, Dict, List, Optional
from promptppm.config import PipelineConfig
from promptppm.recognition.entity_recognizer import PrivacyEntityRecognizer
from promptppm.sanitization.sanitizer import PrivacySanitizer
from promptppm.restoration.restorer import ResponseRestorer
logger = logging.getLogger(__name__)

class PromptPPM:
    def __init__(self, config=None):
        self.config = config or PipelineConfig()
        self._recognizer = PrivacyEntityRecognizer(self.config)
        self._sanitizer = PrivacySanitizer(self.config)
        self._restorer = ResponseRestorer(self.config)
        self._data_loaded = False

    def load_recognition_data(self, data_path=None):
        self._recognizer.load_data(data_path)
        self._data_loaded = True

    def run(self, prompt, epsilon=None, use_rag=True, restore=False, downstream_response=None):
        result = {'original_prompt': prompt}
        if self._data_loaded and use_rag:
            topic, entities = self._recognizer.recognize(prompt)
        else:
            topic, entities = '', []
        result['topic'] = topic
        result['entities'] = entities
        if entities:
            sanitized, replacements = self._sanitizer.sanitize(prompt, entities, epsilon=epsilon)
        else:
            sanitized, replacements = prompt, {}
        result['sanitized_prompt'] = sanitized
        result['replacements'] = replacements
        if restore and downstream_response:
            result['restored_response'] = self._restorer.restore(prompt, sanitized, downstream_response)
        else:
            result['restored_response'] = None
        return result
