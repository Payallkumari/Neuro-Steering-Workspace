from src.io import write_jsonl, read_jsonl

def test_jsonl_roundtrip(tmp_path):
    p=tmp_path/"x.jsonl"; rows=[{"id":"a","x":1},{"id":"b","x":2}]; write_jsonl(p,rows); assert read_jsonl(p)==rows
