"""Small client for the local Ollama server."""
import httpx
from app.config import settings


class LLMError(Exception):
    """A problem the user can fix; the message is shown in the UI."""


def _post(path, body):
    try:
        response = httpx.post(settings.ollama_url + path, json=body, timeout=httpx.Timeout(300, connect=5))
    except httpx.ConnectError:
        raise LLMError('Ollama is not running. Start the Ollama app and try again.')
    except httpx.TimeoutException:
        raise LLMError('The local model took too long. Close other programs and try again.')
    if response.status_code == 404:
        raise LLMError(f"Model not installed. Run: ollama pull {body['model']}")
    if response.is_error:
        raise LLMError(f'Ollama error: {response.text[:200]}')
    return response.json()


def chat(messages, model=None, max_tokens=350):
    data = _post('/api/chat', {
        'model': model or settings.chat_model,
        'messages': messages,
        'stream': False,
        # The image model is large: free its memory straight away on small laptops.
        'keep_alive': 0 if model == settings.vision_model else '15m',
        'options': {'temperature': 0.1, 'num_ctx': 4096, 'num_predict': max_tokens},
    })
    return data['message']['content'].strip()


def embed(texts):
    return _post('/api/embed', {'model': settings.embed_model, 'input': texts, 'keep_alive': '15m'})['embeddings']


def installed_models():
    """Names of installed models, or None when Ollama is not running."""
    try:
        data = httpx.get(settings.ollama_url + '/api/tags', timeout=3).json()
    except (httpx.HTTPError, ValueError):
        return None
    return {m['name'].removesuffix(':latest') for m in data.get('models', [])}
