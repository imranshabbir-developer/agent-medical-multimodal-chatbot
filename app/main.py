import base64
import secrets
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from uuid import uuid4
from app.config import settings
from app import knowledge, llm
from app.agent import graph

ROOT=Path(__file__).resolve().parent.parent
app=FastAPI(title='Medical Agent Educational API',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=settings.allowed_origins.split(','),allow_credentials=False,allow_methods=['GET','POST'],allow_headers=['Authorization','Content-Type'])
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')


class ChatRequest(BaseModel):
    message: str = Field(min_length=1,max_length=4000)
    history: list[dict[str,str]] = Field(default_factory=list,max_length=10)
    image_data: str | None = None

def auth(authorization: str | None):
    if settings.api_token and not secrets.compare_digest(authorization or '',f'Bearer {settings.api_token}'):
        raise HTTPException(status_code=401,detail='Invalid API token')


def saved_history(config):
    # Earlier turns of this conversation from SQLite, for clients that send no history.
    values=graph.get_state(config).values
    if not values.get('answer'):
        return []
    return (values.get('history',[])+[{'role':'user','content':values['question']},{'role':'assistant','content':values['answer']}])[-10:]


def inspect_image(data):
    if not data:
        return ''
    try:
        header,payload=data.split(',',1)
        mime=header.split(';')[0].split(':')[1]
        raw=base64.b64decode(payload,validate=True)
        if mime not in ('image/jpeg','image/png','image/webp') or len(raw)>5_000_000:
            raise ValueError('Only JPEG/PNG/WebP under 5MB supported')
    except (ValueError,IndexError) as exc:
        raise HTTPException(status_code=400,detail=f'Invalid image: {exc}')
    prompt='Describe only the visible, medically relevant features in this image in 3 short sentences. Do not diagnose. If it is unclear or not medical, say so.'
    return llm.chat([{'role':'user','content':prompt,'images':[payload]}],model=settings.vision_model,max_tokens=120)


@app.get('/',response_class=HTMLResponse)
def home():
    return (ROOT/'templates'/'index.html').read_text(encoding='utf-8')

@app.get('/api/health')
def health():
    models=llm.installed_models()
    passages=knowledge.count()
    if models is None:
        problem='Start Ollama'
    elif settings.chat_model not in models:
        problem=f'Run: ollama pull {settings.chat_model}'
    elif settings.embed_model not in models:
        problem=f'Run: ollama pull {settings.embed_model}'
    elif not passages:
        problem='Run: python ingest.py'
    else:
        problem=''
    return {'status':'ok','configured':not problem,'problem':problem,'passages':passages,'tavily':bool(settings.tavily_api_key)}



@app.post('/api/chat')
def chat(
    payload: ChatRequest,
    authorization: str | None = Header(default=None),
    conversation_id: str | None = Header(default=None, alias='X-Conversation-ID')
):
    auth(authorization)

    history=[x for x in payload.history if x.get('role') in ('user','assistant') and isinstance(x.get('content'),str)][:10]

    # SQLite persistent memory: reuse the same conversation thread
    thread_id = conversation_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        if conversation_id and not history:
            history=saved_history(config)

        observation=inspect_image(payload.image_data)

        state=graph.invoke(
            {
                'question':payload.message,
                'history':history,
                'image_description':observation,
                'kb':[],
                'web':[],
                'answer':'',
                'route':''
            },
            config=config
        )

        return {
            'answer':state['answer'],
            'sources': [{'type':'pdf','page':x['page'],'score':x['score']} for x in state['kb']]+[{'type':'web','url':x['url'],'title':x['title']} for x in state['web']],
            'tools': ['book']+(['tavily'] if state['route']=='web' and settings.tavily_api_key else [])+(['vision'] if observation else []),
            'conversation_id':thread_id
        }

    except HTTPException:
        raise
    except llm.LLMError as exc:
        raise HTTPException(503,str(exc))
    except Exception as exc:
        print('Chat error:',repr(exc),flush=True)
        raise HTTPException(502,'Something went wrong. Check the server terminal.')
