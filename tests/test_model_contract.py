from src.model import hook_name

def test_canonical_hook_name():
    assert hook_name(6) == "blocks.6.hook_out"
