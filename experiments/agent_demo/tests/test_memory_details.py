"""Offline request-sidecar association, rendering, and refresh tests."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_demo as demo
from memory_details import read_memory, record_ref, refresh_session
from report_builder import render_directory, section_memory, section_tools
from trace_parser import parse_turn
from test_agent_demo import FakeClient, response


class MemoryDetailsTest(unittest.TestCase):
    def test_recall_match_and_dedup_are_projected_without_reinterpreting_legacy_results(self):
        match = {'success': True, 'matched': True, 'results': [], 'deduplicated_count': 3,
                 'retrieval_status': 'complete'}
        trace = {'tool_calls': [{'agent_type': 'general', 'tool_name': 'read_memory',
                    'tool_use_id': 'one', 'success': True, 'result_success': True,
                    'matched': True, 'deduplicated_count': 3, 'retrieval_status': 'complete',
                    'new_result_count': 0}]}
        turn = parse_turn(response()['data'], trace, None, question='历史问题', ordinal=1,
                          session_alias='会话', same_session=True)
        self.assertTrue(turn['tools'][0]['matched'])
        self.assertEqual(turn['tools'][0]['deduplicated_count'], 3)
        self.assertEqual(turn['tools'][0]['new_result_count'], 0)
        turn['memory_details'] = {'request': {'events': [
            {'event': 'memory_tool', 'agent': 'general', 'model_round': 1, 'result': match},
            {'event': 'memory_tool', 'agent': 'general', 'model_round': 2,
             'result': {'success': True, 'matched': False, 'results': []}},
        ]}}
        for page in (section_memory(turn), section_tools(turn)):
            for label in ('检索状态', '有效匹配（去重前）', '上下文去重数', '新增结果数'):
                self.assertIn(label, page)
        self.assertIn('旧协议 matched（去重后是否有新增结果）', section_memory(turn))

    def test_pending_to_complete_refresh_without_new_chat(self):
        (demo.ROOT / 'data/agent_demo').mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=demo.ROOT / 'data/agent_demo') as temp:
            directory = Path(temp)
            (directory / 'turns').mkdir()
            records = directory / 'records'
            records.mkdir()
            rid, job = record_ref('private-request-1'), 'mock-job'
            parent_path = records / (rid+'.json')
            background_path = records / (rid+'.background.json')
            class Client(FakeClient):
                def chat(self, payload):
                    parent = {'version':'memory-trace-v1','record_id':rid,'kind':'request','status':'complete',
                              'origin_client_ref':record_ref(payload['client_request_id']), 'events':[
                        {'event':'memory_read','working':{'read_count':1,'read_limit':20,'rows':[
                            {'index':1,'role':'user','content':'<script>unsafe</script>'}]},
                         'summary':{'exists':False,'chars':0},'episodic':{'count':0},'profile':{},
                         'state':{'intent_tasks':{'active':['rate_limit']}}},
                        {'event':'context_selected','parts':[{'source':'working_history','indices':[1]}]},
                        {'event':'model_input','stage':'agent.technical','call':1,'sources':[
                            {'source':'working_history','indices':[1],'chars':10,'estimated_tokens':3}]},
                        {'event':'memory_turns','count':2,'selected':['2'],'available':['1'],
                         'history_token_budget':4000,'episodic_selected':[]},
                        {'event':'memory_tool','agent':'technical','model_round':1,'tool_ref':'mock-recall',
                         'executed':True,'reused':False,'success':True,
                         'arguments':{'query':'之前的401'},'result':{'success':True,'results':[{'turn':'1'}]}},
                        {'event':'model_input','stage':'agent.technical','call':2,'sources':[
                            {'source':'tool_result','tool_ref':'mock-recall','chars':20,'estimated_tokens':8}]},
                        {'event':'memory_commit','status':'committed','receipt_committed':True},
                        {'event':'background_link','job_ref':job}]}
                    demo.write_json(parent_path,parent)
                    return super().chat(payload)
            client = Client([response()])
            rows = demo.run_session(directory,['测试'],'demo-account',None,client,evidence_enabled=True,
                                    evidence_dir=records,memory_dir=records,wait_memory=False)
            details = rows[0]['memory_details']
            self.assertEqual(details['background_status'],'pending')
            self.assertEqual(details['status'],'recorded')
            self.assertEqual(len(client.posts),1)
            original = json.loads(parent_path.read_text(encoding='utf8'))
            background = {'version':'memory-trace-v1','record_id':rid,'kind':'background','status':'complete',
                          'job_ref':'wrong-job','origin_client_ref':original['origin_client_ref'],
                          'events':[{'event':'profile_update','status':'success','after':{'preferences':['中文']}}]}
            demo.write_json(background_path,background)
            cid = client.posts[0]['client_request_id']
            self.assertEqual(read_memory(records,'private-request-1',cid)['background_status'],'pending')
            self.assertEqual(read_memory(records,'private-request-1','wrong-client')['status'],'unrecorded')
            background['job_ref'] = job
            demo.write_json(background_path,background)
            refresh_session(directory,records,demo.write_json)
            report, rows = render_directory(directory)
            self.assertEqual(rows[0]['memory_details']['background_status'],'complete')
            page = report.read_text(encoding='utf8')
            for label in ('记忆读取 Memory Read','上下文构建 Context Construction','记忆写入 Memory Update',
                          '跨轮次记忆变化','agent.technical','profile_update','Agent 主动历史回读',
                          '后续实际模型输入调用','mock-recall'):
                self.assertIn(label,page)
            self.assertIn('&lt;script&gt;unsafe&lt;/script&gt;',page)
            self.assertNotIn('private-request-1',page)
            self.assertNotIn('private-conversation',page)
            self.assertEqual(len(client.posts),1)
