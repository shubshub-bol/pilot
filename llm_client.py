import logging
import json
from google import genai
from google.genai import types
from openai import OpenAI

import config

# Setup logger
logger = logging.getLogger("research_pilot.llm_client")
logging.basicConfig(level=logging.INFO)

class LLMClient:
    """A unified abstraction layer for interacting with Gemini and OpenAI LLMs."""

    def __init__(self):
        # Validate that the config is correct before starting
        config.validate_config()
        
        self.provider = config.LLM_PROVIDER
        
        if self.provider == "gemini":
            logger.info("Initializing Google GenAI client...")
            self.client = genai.Client(api_key=config.GEMINI_API_KEY)
            self.llm_model = config.GEMINI_LLM_MODEL
            self.embed_model = config.GEMINI_EMBEDDING_MODEL
        elif self.provider == "openai":
            logger.info("Initializing OpenAI/Groq client...")
            args = {"api_key": config.OPENAI_API_KEY}
            if config.OPENAI_BASE_URL:
                args["base_url"] = config.OPENAI_BASE_URL
            self.client = OpenAI(**args)
            self.llm_model = config.OPENAI_LLM_MODEL
            self.embed_model = config.OPENAI_EMBEDDING_MODEL
        else:
            raise ValueError(f"Unknown LLM provider: {self.provider}")

    def generate_text(self, prompt: str, system_instruction: str = None, json_mode: bool = False) -> str:
        """
        Generates text using the selected LLM provider.
        Supports optional system instructions, JSON mode, and retry logic on transient errors.
        """
        if self.provider == "gemini":
            import time
            for attempt in range(4): # up to 4 attempts
                try:
                    # Setup configuration
                    cfg = types.GenerateContentConfig()
                    if system_instruction:
                        cfg.system_instruction = system_instruction
                    if json_mode:
                        cfg.response_mime_type = "application/json"
                        # Add a strong hint to prompt if json_mode
                        if "json" not in prompt.lower():
                            prompt += "\n\nIMPORTANT: Return the response strictly as a valid JSON object."

                    response = self.client.models.generate_content(
                        model=self.llm_model,
                        contents=prompt,
                        config=cfg
                    )
                    return response.text
                except Exception as e:
                    err_str = str(e)
                    # Retry on 503 (Unavailable), 429 (Resource Exhausted / Rate Limit), or other temporary socket issues
                    if ("503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 3:
                        wait_time = 2.0 * (attempt + 1)
                        logger.warning(f"Gemini API experiencing transient error (503/429). Retrying in {wait_time}s... (Attempt {attempt+1}/4). Error: {e}")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"Gemini generation error: {e}")
                        raise e

        elif self.provider == "openai":
            try:
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                
                user_content = prompt
                if json_mode and "json" not in user_content.lower():
                    user_content += "\n\nIMPORTANT: Return the response strictly as a valid JSON object."
                
                messages.append({"role": "user", "content": user_content})

                args = {
                    "model": self.llm_model,
                    "messages": messages,
                }
                if json_mode:
                    args["response_format"] = {"type": "json_object"}

                response = self.client.chat.completions.create(**args)
                return response.choices[0].message.content
            except Exception as e:
                logger.error(f"OpenAI generation error: {e}")
                raise e

    def get_embeddings(self, text: str) -> list[float]:
        """
        Generates a vector embedding for the given text.
        Features automatic model fallback (to embedding-001) and retries on transient errors.
        """
        if not text or not text.strip():
            # Return an empty embedding or small dummy embedding if text is empty
            return [0.0] * 768

        if self.provider == "gemini":
            import time
            models_to_try = [self.embed_model, "embedding-001"]
            last_err = None
            
            for model_name in models_to_try:
                for attempt in range(3): # up to 3 attempts per model
                    try:
                        response = self.client.models.embed_content(
                            model=model_name,
                            contents=text
                        )
                        if isinstance(response.embeddings, list):
                            return response.embeddings[0].values
                        return response.embeddings.values
                    except Exception as e:
                        last_err = e
                        err_str = str(e)
                        
                        # If the embedding model is not found, drop out of this retry loop and try next model
                        if "404" in err_str or "NOT_FOUND" in err_str or "not supported" in err_str:
                            logger.warning(f"Embedding model '{model_name}' not supported or not found. Switching to fallback...")
                            break
                            
                        # Retry on 503/429 errors
                        if ("503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str) and attempt < 2:
                            wait_time = 2.0 * (attempt + 1)
                            logger.warning(f"Gemini embedding API experiencing transient error. Retrying in {wait_time}s... (Attempt {attempt+1}/3). Error: {e}")
                            time.sleep(wait_time)
                        else:
                            break
            
            logger.error(f"Gemini embedding error: {last_err}")
            raise last_err

        elif self.provider == "openai":
            try:
                response = self.client.embeddings.create(
                    model=self.embed_model,
                    input=text
                )
                return response.data[0].embedding
            except Exception as e:
                logger.error(f"OpenAI embedding error: {e}")
                raise e

    def generate_json(self, prompt: str, system_instruction: str = None) -> dict:
        """Generates text and parses it into a JSON dictionary, with error recovery."""
        response_text = self.generate_text(prompt, system_instruction=system_instruction, json_mode=True)
        try:
            # Strip markdown fences if the model still outputs them in JSON mode
            cleaned_text = response_text.strip()
            if cleaned_text.startswith("```"):
                # find first new line and last ```
                lines = cleaned_text.split("\n")
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines[-1].startswith("```"):
                    lines = lines[:-1]
                cleaned_text = "\n".join(lines).strip()
            return json.loads(cleaned_text)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Failed to parse JSON response: {response_text}. Error: {e}. Attempting clean parse...")
            # Simple regex search for { ... } as a fallback
            try:
                start_idx = response_text.find("{")
                end_idx = response_text.rfind("}")
                if start_idx != -1 and end_idx != -1:
                    json_str = response_text[start_idx:end_idx + 1]
                    return json.loads(json_str)
            except Exception as err:
                logger.error(f"Fallback JSON parsing also failed. Original text: {response_text}. Error: {err}")
            raise e
