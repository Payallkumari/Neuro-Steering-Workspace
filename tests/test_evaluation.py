from src.evaluation import intervention_metrics

def test_changed_output_detected():
    m=intervention_metrics("Paris is the capital.","The capital is Paris.",expected="Paris",injected_text="Paris")
    assert m["output_changed"] == 1.0
    assert m["intervened_expected_hit"] == 1.0
