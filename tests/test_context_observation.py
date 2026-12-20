from core import context_observation as observer


def test_disabled_and_statistics_only(monkeypatch):
    monkeypatch.delenv('MODELDESK_CONTEXT_AUDIT',raising=False)
    assert observer.summarize_request({}) is None
    monkeypatch.setenv('MODELDESK_CONTEXT_AUDIT','1')
    class Tokenizer:
        def encode(self,text,**kwargs):return list(text)
    monkeypatch.setattr(observer,'tokenizer',lambda:Tokenizer())
    stats=observer.summarize_request({'system':'sensitive secret example','messages':[{'role':'user','content':'private text'}]})
    import json
    assert 'sensitive secret example' not in json.dumps(stats)
    assert stats['estimated_total']>0
