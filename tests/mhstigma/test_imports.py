def test_core_imports():
    import main
    from data import mhstigma
    from model import stigmarouter_srw_flow
    from model import stigmarouter_route_targets
    from model import mhstigma_supervised_router

    assert main.get_args
    assert mhstigma.LABEL_TO_ID["Non-stigmatized"] == 0
    assert stigmarouter_srw_flow.run_stigmarouter_srw_flow
    assert "safe_non_to_stigma" in stigmarouter_route_targets.ROUTE_TARGET_POLICIES
    assert "confidence_linear_hfused" in mhstigma_supervised_router.ROUTE_HEAD_TYPES
