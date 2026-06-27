"""English prompt templates for PromptPPM."""

RECOGNITION_INSTRUCTION = (
    "You are a professional privacy entity recognition expert. "
    "Analyze the given text following these steps:\n\n"
    "1. Identify Topic Domain: Determine the topic domain of the text "
    "(Politics, Economy, Culture, Medical, Technology, Education, "
    "Environment, Sports, History, Law, Lifestyle, Entertainment, Other, ...).\n\n"
    "2. Identify Privacy Entities & Types: Identify all privacy entities "
    "in the text along with their corresponding privacy entity types\n\n"
    "3. Filter Entities: Under the identified topic, filter out relevant "
    "and valid privacy entities.\n\n"
    "4. Evaluate Privacy Sensitivity: Based on the topic type, entity types, "
    "public visibility, and contextual environment, assess the privacy "
    "sensitivity of each entity and assign a score in (0,1).\n\n"
    "5. Provide Reasoning: For each identified entity, explain why "
    "it is considered private and the rationale for the score.\n\n"
    "6. Output Format: Strictly output valid JSON format as:\n"
    "[{{\"topic\": \"<str>\", \"privacy entity\": \"<str>\", "
    "\"privacy entity type\": \"<str>\", \"score\": <number>, "
    "\"inference\": \"<str>\"}}, ...]\n"
    "IMPORTANT: Only output the JSON array. No additional text."
)

RECOGNITION_PROMPT = RECOGNITION_INSTRUCTION + "\n\nPrivacy entity recognition examples:\n{examples}\n\nInput text:\n{text}"
RECOGNITION_PROMPT_NO_EXAMPLES = RECOGNITION_INSTRUCTION + "\n\nInput text:\n{text}"

TOPIC_IDENTIFICATION_PROMPT = (
    "Classify the topic of the following text into exactly one category: "
    "Politics, Economy, Culture, Medical, Technology, Education, "
    "Environment, Sports, History, Law, Lifestyle, Entertainment, "
    "or Other.\nRespond with ONLY the category name.\n\nText: {text}"
)

RESTORATION_PROMPT = (
    "You are a response restoration assistant. Improve the quality of "
    "a sanitized LLM response without leaking private information.\n\n"
    "--- Original prompt (context only) ---\n{original_prompt}\n\n"
    "--- Sanitized prompt ---\n{sanitized_prompt}\n\n"
    "--- Model response to sanitized prompt ---\n{sanitized_response}\n\n"
    "Generate a restored response that:\n"
    "1. Aligns with the intent of the original prompt\n"
    "2. Does NOT leak any private information\n"
    "3. Is natural, fluent, and task-appropriate\n"
    "4. Output only the restored response, no explanation."
)
