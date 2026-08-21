import pytest

from paddle_phi_analyzer.frontend.language_analysis import (
    LanguageFrontendError,
    TextFrontend,
    register_frontend,
)


def test_frontend_registry_rejects_duplicate_ids_and_languages():
    with pytest.raises(LanguageFrontendError, match='编号重复'):
        register_frontend(TextFrontend())

    with pytest.raises(LanguageFrontendError, match='已经有前端'):
        register_frontend(
            TextFrontend(
                languages=frozenset({'python'}),
                frontend_id='custom-python',
            )
        )
