import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


class Translator:
    """
    Translation class for translating Swedish answers to other languages.
    Uses OpenAI's ChatOpenAI model for translation.
    """
    
    def __init__(self, model: str = "gpt-4.1-nano", temperature: float = 0):
        """
        Initialize the Translator.
        
        Args:
            model: The OpenAI model to use for translation
            temperature: Temperature setting for the LLM
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is not set")
        
        self.llm = ChatOpenAI(model=model, temperature=temperature)
    
    def translate(self, text: str, target_language: str, source_language: str = "sv") -> str:
        """
        Translate text from source language to target language.
        
        Args:
            text: The text to translate (Swedish by default)
            target_language: Target language code (e.g., "en", "sv")
            source_language: Source language code (default: "sv" for Swedish)
        
        Returns:
            Translated text in the target language
        """
        # If target language is Swedish, return as-is
        if target_language == "sv":
            return text
        
        # Map language codes to full names for better translation
        language_names = {
            "en": "English",
            "sv": "Swedish",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
            "pt": "Portuguese",
            "nl": "Dutch",
            "pl": "Polish",
            "ru": "Russian",
            "ja": "Japanese",
            "zh": "Chinese",
            "ko": "Korean",
            "ar": "Arabic",
            "hi": "Hindi",
            "tr": "Turkish",
            "vi": "Vietnamese",
            "th": "Thai",
            "cs": "Czech",
            "da": "Danish",
            "fi": "Finnish",
            "no": "Norwegian",
            "ro": "Romanian",
            "hu": "Hungarian",
            "el": "Greek",
            "he": "Hebrew",
            "id": "Indonesian",
            "ms": "Malay",
            "uk": "Ukrainian",
        }
        
        target_lang_name = language_names.get(target_language.lower(), target_language.upper())
        source_lang_name = language_names.get(source_language.lower(), source_language.upper())
        
        translation_prompt = (
            f"Translate the following {source_lang_name} text to {target_lang_name}. "
            f"Preserve the meaning, tone, and structure. "
            f"Only return the translation, nothing else. Do not add any explanations or notes.\n\n"
            f"{source_lang_name} text:\n{text}"
        )
        
        translation_messages = [
            SystemMessage(content="You are a professional translator. Translate accurately and naturally, preserving the original meaning and tone."),
            HumanMessage(content=translation_prompt)
        ]
        
        translation_response = self.llm.invoke(translation_messages)
        return translation_response.content
