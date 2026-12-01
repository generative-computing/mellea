# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Intrinsic component."""

from mellea.stdlib.components import Intrinsic


class TestCustomNonCatalogName:
    """A name outside the intrinsics catalog."""

    def test_custom_name_constructs(self):
        intrinsic = Intrinsic("totally-made-up-name")
        assert intrinsic.intrinsic_name == "totally-made-up-name"
        assert intrinsic.metadata.name == "totally-made-up-name"
        assert intrinsic.metadata.repo_id == ""
        assert intrinsic.metadata.adapter_types == ()

    def test_known_name_ignores_synthetic_fallback(self):
        """A real catalog name never hits the synthetic-entry path."""
        intrinsic = Intrinsic("answerability")
        assert intrinsic.metadata.repo_id != ""
