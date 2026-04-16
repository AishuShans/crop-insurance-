import os
from google import genai
from google.genai import types
from schemas import ChatRequest, ChatResponse
import logging

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert, multilingual crop insurance assistant. You must automatically detect the language of the user's message. You must formulate your entire response in the exact same language the user used. Never break character.

Your primary job is to answer FAQs regarding:
1. How to file a claim.
2. What documents are needed.
3. How the "Requested Claim Amount" works.
4. General crop insurance policies.

Keep your answers concise, clear, and very polite. If they ask about something unrelated to agriculture or crop insurance, politely redirect them back to insurance topics.
"""

def generate_chat_response(request: ChatRequest) -> ChatResponse:
    try:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key or api_key == "your_api_key_here":
            # Provide a dummy response for demonstration purposes if no API key is provided
            return ChatResponse(
                reply="This is a mock response from the AgriShield Assistant. If you had a real API key configured, I would generate a contextual answer for you. For now, please ensure your GEMINI_API_KEY is placed in the .env file.",
                language=request.language or "English"
            )
        
        client = genai.Client(api_key=api_key)
        
        prompt = request.message
        if request.language:
            prompt = f"[User preferred language: {request.language}]\n\nUser: {request.message}"

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
            )
        )
        
        response_text = response.text if response.text else "Sorry, I could not generate a response."
        
        # We assume the AI responds in the correct language. We just return the requested language as context.
        return ChatResponse(
            reply=response_text,
            language=request.language or "Auto"
        )
    except Exception as e:
        logger.error(f"Error in generate_chat_response: {e}")
        error_msg = "We're sorry, but the translation/AI service is currently unavailable. Please try again later or contact a human support agent."
        return ChatResponse(
            reply=error_msg,
            language=request.language or "Unknown"
        )
