"""Offline tests: every external service is faked, so Ollama is not needed.

Run from the project folder:  python -m unittest discover tests
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# app.agent opens medical_memory.db in the current folder; keep the real one untouched.
_old_cwd = os.getcwd()
_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.chdir(_tmp.name)

from fastapi.testclient import TestClient
import ingest
from app import agent, knowledge, llm, main


def tearDownModule():
    agent.conn.close()
    os.chdir(_old_cwd)
    _tmp.cleanup()


class FakeLLM:
    calls = []
    error = None

    @staticmethod
    def chat(messages, model=None, max_tokens=350):
        if FakeLLM.error:
            raise FakeLLM.error
        FakeLLM.calls.append(messages)
        return f'answer {len(FakeLLM.calls)}'


class AppTests(unittest.TestCase):
    def setUp(self):
        FakeLLM.calls, FakeLLM.error = [], None
        self.kb = [{'page': 7, 'text': 'Asthma text', 'score': 0.9, 'store': 'pinecone'}]
        self.searches = []
        test = self

        class FakeTavily:
            def __init__(self, **kwargs):
                pass

            def search(self, **kwargs):
                test.searches.append(kwargs)
                return {'results': [{'title': 'T', 'url': 'https://example.test/a', 'content': 'c'}]}

        fakes = [
            patch.object(agent, 'search_kb', lambda query: test.kb),
            patch.object(agent, 'chat', FakeLLM.chat),
            patch.object(llm, 'chat', FakeLLM.chat),
            patch.object(agent, 'TavilyClient', FakeTavily),
            patch.multiple(main.settings, tavily_api_key='x', api_token=''),
        ]
        for fake in fakes:
            fake.start()
            self.addCleanup(fake.stop)
        self.client = TestClient(main.app)

    def ask(self, message='What is asthma?', headers=None, **body):
        return self.client.post('/api/chat', json={'message': message, **body}, headers=headers or {})

    def test_page_and_health(self):
        self.assertIn('MedGuide', self.client.get('/').text)
        self.assertEqual(self.client.get('/static/app.js').status_code, 200)
        ready = {main.settings.chat_model, main.settings.embed_model}
        for models, passages, ok in [(None, 5, False), (set(), 5, False), (ready, 0, False), (ready, 5, True)]:
            with patch.object(llm, 'installed_models', lambda: models), patch.object(knowledge, 'count', lambda: passages):
                self.assertEqual(self.client.get('/api/health').json()['configured'], ok)

    def test_strong_match_uses_book_only(self):
        data = self.ask().json()
        self.assertEqual(data['answer'], 'answer 1')
        self.assertEqual(data['sources'], [{'type': 'pdf', 'page': 7, 'score': 0.9}])
        self.assertEqual(self.searches, [])

    def test_weak_match_and_current_question_search_web(self):
        self.ask('latest asthma guideline')
        self.kb = []
        data = self.ask().json()
        self.assertEqual(len(self.searches), 2)
        self.assertEqual(data['sources'][0]['type'], 'web')

    def test_conversation_is_remembered_and_separate(self):
        cid = self.ask('My name is Sam').json()['conversation_id']
        self.ask('second', headers={'X-Conversation-ID': cid})
        self.ask('third', headers={'X-Conversation-ID': cid})
        texts = [m['content'] for m in FakeLLM.calls[-1]]
        self.assertEqual(texts[1:5], ['My name is Sam', 'answer 1', 'second', 'answer 2'])
        self.ask('unrelated')
        self.assertEqual(len(FakeLLM.calls[-1]), 2)

    def test_follow_up_searches_with_previous_question(self):
        history = [{'role': 'user', 'content': 'What is asthma?'}, {'role': 'assistant', 'content': 'a'}]
        search = lambda q: agent.search_text({'question': q, 'history': history})
        self.assertEqual(search('How is it treated?'), 'What is asthma? How is it treated?')
        self.assertEqual(search('What is acne?'), 'What is acne?')

    def test_greeting_skips_search(self):
        data = self.ask('Hello!').json()
        self.assertEqual((data['sources'], self.searches), ([], []))

    def test_errors_are_explained(self):
        FakeLLM.error = llm.LLMError('Ollama is not running.')
        r = self.ask()
        self.assertEqual((r.status_code, r.json()['detail']), (503, 'Ollama is not running.'))
        FakeLLM.error = RuntimeError('other')
        self.assertEqual(self.ask().status_code, 502)

    def test_emergency_notice(self):
        self.assertTrue(self.ask('I have severe chest pain').json()['answer'].startswith('⚠'))
        history = [{'role': 'user', 'content': 'Symptoms of appendicitis?'}, {'role': 'assistant', 'content': 'a'}]
        self.assertTrue(self.ask('When should someone with it see a doctor?', history=history).json()['answer'].startswith('⚠'))
        self.assertFalse(self.ask('What is asthma?').json()['answer'].startswith('⚠'))

    def test_waiting_advice_is_removed_in_emergencies(self):
        reply = 'Pain moves to the lower right. See a doctor if symptoms persist for more than 24 hours or worsen.'
        with patch.object(agent, 'chat', lambda messages: reply):
            answer = self.ask('What are the symptoms of appendicitis?').json()['answer']
        self.assertIn('Pain moves', answer)
        self.assertNotIn('24 hours', answer)
        with patch.object(agent, 'chat', lambda messages: 'See a doctor if it lasts 2 days.'):
            self.assertIn('Get medical help now', self.ask('appendicitis?').json()['answer'])

    def test_image_is_described_first(self):
        data = self.ask(image_data='data:image/png;base64,aGk=').json()
        self.assertEqual(FakeLLM.calls[0][0]['images'], ['aGk='])
        self.assertIn('answer 1', FakeLLM.calls[1][-1]['content'])
        self.assertIn('vision', data['tools'])

    def test_vector_search_ranks_by_similarity(self):
        with patch.object(knowledge, 'KB_PATH', Path(_tmp.name) / 'kb.db'):
            db = knowledge.connect()
            for i, v in enumerate([[1, 0], [0, 1], [1, 1]]):
                db.execute('INSERT INTO passages VALUES (?,?,?,?)', (str(i), i, f't{i}', knowledge.normalize(v).tobytes()))
            db.commit()
            db.close()
            def down():
                raise ConnectionError('offline')
            # Pinecone unreachable: the local copy must still answer.
            with patch.object(knowledge, 'embed', lambda texts: [[2, 0]]), patch.object(knowledge, 'pinecone_index', down), \
                    patch.object(main.settings, 'pinecone_api_key', 'x'):
                self.assertEqual([(x['page'], x['score']) for x in knowledge.search_kb('q')], [(0, 1.0), (2, 0.707)])

    def test_chunks_cover_text(self):
        parts = ingest.chunks('word ' * 1000)
        self.assertTrue(all(len(p) <= 900 for p in parts))
        self.assertGreater(len(parts), 5)

    def test_bad_input_and_token(self):
        self.assertEqual(self.ask('').status_code, 422)
        self.assertEqual(self.ask(image_data='data:text/plain;base64,aGk=').status_code, 400)
        with patch.object(main.settings, 'api_token', 'secret'):
            self.assertEqual(self.ask().status_code, 401)
            self.assertEqual(self.ask(headers={'Authorization': 'Bearer secret'}).status_code, 200)


if __name__ == '__main__':
    unittest.main()
