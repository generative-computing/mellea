# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Upload a trained adapter to Hugging Face Hub in the intrinsic directory layout.

Creates or updates a private Hugging Face repository and uploads adapter weights
into a `<intrinsic_name>/<base_model>/<adapter_type>` sub-directory, together with
the required `io.yaml` configuration file. If an `INTRINSIC_README.md` exists in
the weight directory it is also uploaded as the repository's root `README.md`.
Requires an authenticated Hugging Face token obtained by setting `HF_TOKEN`
or running `hf auth login`.
"""

import os
import posixpath
import shutil
import tempfile
from typing import Literal

try:
    from huggingface_hub import (
        RepoUrl,
        create_repo,
        get_token,
        upload_file,
        upload_folder,
    )
except ImportError as e:
    raise ImportError(
        "The 'm adapter upload' command requires extra dependencies. "
        'Please install them with: pip install "mellea[hf]"'
    ) from e


def upload_intrinsic(
    weight_path: str,
    model_name: str,
    base_model: str,
    type: Literal["lora", "alora"],
    io_yaml: str,
    private: bool = True,
):
    """Upload an adapter to Hugging Face Hub using the intrinsic directory layout.

    Creates or updates a private Hugging Face repository and uploads adapter
    weights into a `<intrinsic_name>/<base_model>/<adapter_type>` sub-directory,
    together with the `io.yaml` configuration file. If an
    `INTRINSIC_README.md` exists in the weight directory it is also uploaded
    as the repository root `README.md`.

    Args:
        weight_path (str): Local directory containing the adapter weights
            (output of `save_pretrained`).
        model_name (str): Target Hugging Face repository name in
            `"<userid>/<intrinsic_name>"` format (e.g. `"acme/carbchecker-alora"`).
        base_model (str): Base model ID or path (e.g.
            `"ibm-granite/granite-3.3-2b-instruct"`). Must contain at most
            one `"/"` separator.
        type (Literal['lora', 'alora']): Adapter type, used as the leaf
            directory name in the repository layout.
        io_yaml (str): Path to the `io.yaml` configuration file for
            intrinsic input/output processing.
        private (bool): Whether the repository should be private. Currently
            only `True` is supported.

    Raises:
        AssertionError: If `weight_path` or `io_yaml` do not exist, if
            `private` is `False`, if `base_model` contains more than one
            `"/"` separator, or if `model_name` does not contain exactly
            one `"/"` separator.
        OSError: If no Hugging Face authentication token is found.
    """
    temp_dir = None
    try:
        assert os.path.exists(weight_path)
        assert os.path.exists(io_yaml)
        assert private, "not implemented."

        token = get_token()
        if token is None:
            raise OSError(
                "Hugging Face token not found. Set `HF_TOKEN` or run `hf auth login` first."
            )

        _url: RepoUrl = create_repo(
            repo_id=model_name, token=token, private=private, exist_ok=True
        )
        hf_path = _url.url
        print(hf_path)

        temp_dir = tempfile.mkdtemp()

        # use granite-3.3-2b-instruct if the base model is granite-3.3-2b-instruct
        # use granite-3.3-2b-instruct if the base model is ibm-granite/granite-3.3-2b-instruct
        assert len(base_model.split("/")) <= 2
        base_model_path = (
            base_model if "/" not in base_model else base_model.split("/")[1]
        )

        # Create directory structure: intrinsic_name / base_model_path / adapter_type
        target_dir = os.path.join(temp_dir, model_name, base_model_path, type)
        os.makedirs(target_dir, exist_ok=True)

        # Copy the model files to the staging directory, adding io.yaml and
        # leaving out README.md, without touching the source directory.
        shutil.copytree(
            weight_path,
            target_dir,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("README.md"),
        )
        shutil.copy2(io_yaml, target_dir)

        # Commit and push changes
        assert len(model_name.split("/")) == 2
        intrinsic_name = model_name.split("/")[1]
        upload_folder(
            repo_id=model_name,
            folder_path=target_dir,
            path_in_repo=posixpath.join(intrinsic_name, base_model_path, type),
            commit_message="Upload adapter weights as intrinsic.",
            token=token,
        )

        # Upload INTRINSIC_README.md as the repo root README.md if it exists.
        readme_path = os.path.join(weight_path, "INTRINSIC_README.md")
        if os.path.exists(readme_path):
            upload_file(
                path_or_fileobj=readme_path,
                path_in_repo="README.md",
                repo_id=model_name,
                commit_message="Upload intrinsic README.",
                token=token,
            )
    finally:
        # Clean up temporary directory
        if temp_dir is not None:
            shutil.rmtree(temp_dir)
