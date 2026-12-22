import io
import json
import unittest
from unittest.mock import patch

from redrsi_serve.scheduler_and_agents import OpenAICompatibleLLMClient, _extract_json_dict


class LLMResponseTests(unittest.TestCase):
    def test_unclosed_reasoning_must_not_promote_embedded_schema(self):
        with self.assertRaisesRegex(ValueError,'Unfinished reasoning'):
            _extract_json_dict('<think>Example: {"summary":"...","target_scope":"..."}')

    def test_truncated_and_placeholder_responses_retry_before_returning_candidate(self):
        responses=[
            {'choices':[{'finish_reason':'length','message':{'content':'<think>Example: {"summary":"..."}'}}],
             'usage':{'prompt_tokens':10,'completion_tokens':8}},
            {'choices':[{'finish_reason':'stop','message':{'content':'{"summary":"...","target_scope":"..."}'}}],
             'usage':{'prompt_tokens':11,'completion_tokens':9}},
            {'choices':[{'finish_reason':'stop','message':{'content':'{"action":"propose_candidate","summary":"Inspect the active attention launch","inspect_targets":[]}'}}],
             'usage':{'prompt_tokens':12,'completion_tokens':10}}]
        requests=[]
        def call(req, **kwargs):
            requests.append(json.loads(req.data))
            return io.BytesIO(json.dumps(responses.pop(0)).encode())
        client=OpenAICompatibleLLMClient(api_base='http://127.0.0.1/v1',api_key='test',model='test')
        with patch('redrsi_serve.scheduler_and_agents._DIRECT_OPENER.open',side_effect=call):
            result, _, _=client.chat_json_with_stats('system','task')
        self.assertEqual(result['action'],'propose_candidate')
        self.assertEqual([p['max_tokens'] for p in requests],[8192,16384,32768])
        self.assertEqual(client.reported_prompt_tokens,33)
        self.assertEqual(client.reported_completion_tokens,27)
        # Reasoning model must be forced to emit the JSON decision directly:
        # thinking disabled, no reasoning_effort forwarded even if requested.
        self.assertTrue(all(p.get('chat_template_kwargs') == {'thinking': False} for p in requests))
        self.assertTrue(all('reasoning_effort' not in p for p in requests))

    def test_thinking_can_be_opted_in_via_env(self):
        responses=[
            {'choices':[{'finish_reason':'stop','message':{'content':'{"action":"abstain","summary":"x"}'}}],
             'usage':{'prompt_tokens':5,'completion_tokens':3}}]
        requests=[]
        def call(req, **kwargs):
            requests.append(json.loads(req.data))
            return io.BytesIO(json.dumps(responses.pop(0)).encode())
        client=OpenAICompatibleLLMClient(api_base='http://127.0.0.1/v1',api_key='test',model='test')
        with patch.dict('os.environ', {'REDRSI_LLM_DISABLE_THINKING': '0'}):
            with patch('redrsi_serve.scheduler_and_agents._DIRECT_OPENER.open',side_effect=call):
                client.chat_json_with_stats('system','task',reasoning_effort='medium')
        self.assertNotIn('chat_template_kwargs', requests[0])
        self.assertEqual(requests[0]['reasoning_effort'], 'medium')

    def test_generic_cloud_400_strips_chat_template_kwargs_without_echoing_field_name(self):
        import urllib.error
        requests = []
        def call(req, **kwargs):
            payload = json.loads(req.data)
            requests.append(payload)
            if 'chat_template_kwargs' in payload:
                raise urllib.error.HTTPError(
                    req.full_url, 400, 'Bad Request', {},
                    io.BytesIO(b'{"error":{"message":"Extra inputs are not permitted"}}'),
                )
            return io.BytesIO(json.dumps({
                'choices': [{'finish_reason': 'stop', 'message': {'content': '{"action":"abstain","summary":"ok"}'}}],
                'usage': {'prompt_tokens': 8, 'completion_tokens': 4},
            }).encode())
        client = OpenAICompatibleLLMClient(api_base='http://127.0.0.1/v1', api_key='test', model='test')
        with patch('redrsi_serve.scheduler_and_agents._DIRECT_OPENER.open', side_effect=call):
            res, _, _ = client.chat_json_with_stats('system', 'task')
        self.assertEqual(res['action'], 'abstain')
        self.assertEqual(len(requests), 2)
        self.assertIn('chat_template_kwargs', requests[0])
        self.assertNotIn('chat_template_kwargs', requests[1])
        self.assertIn('response_format', requests[1])

if __name__=='__main__':unittest.main()
