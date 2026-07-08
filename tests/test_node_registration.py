"""
Test that all nodes are properly registered and importable
"""
import pytest
import sys

# Import directly from nodes submodule to bypass __init__.py
# This is necessary because __init__.py skips imports during pytest
sys.path.insert(0, '.')


@pytest.mark.unit
def test_import_torch():
    """Test that PyTorch is available"""
    import torch
    assert torch.__version__ is not None
    print(f"PyTorch version: {torch.__version__}")


@pytest.mark.unit
def test_import_nodes():
    """Test that node mappings can be imported"""
    # Import directly from nodes module, not from __init__.py
    from nodes.load_model import NODE_CLASS_MAPPINGS as LOAD_MAPPINGS
    from nodes.segmentation import NODE_CLASS_MAPPINGS as SEG_MAPPINGS
    from nodes.sam3_video_nodes import NODE_CLASS_MAPPINGS as VIDEO_MAPPINGS

    # Combine all mappings
    all_mappings = {}
    all_mappings.update(LOAD_MAPPINGS)
    all_mappings.update(SEG_MAPPINGS)
    all_mappings.update(VIDEO_MAPPINGS)

    assert isinstance(all_mappings, dict)
    assert len(all_mappings) > 0
    print(f"Loaded {len(all_mappings)} nodes")


@pytest.mark.unit
def test_required_nodes_registered():
    """Test that all required nodes are registered"""
    # Import directly from nodes module
    from nodes.load_model import NODE_CLASS_MAPPINGS as LOAD_MAPPINGS
    from nodes.segmentation import NODE_CLASS_MAPPINGS as SEG_MAPPINGS
    from nodes.sam3_video_nodes import NODE_CLASS_MAPPINGS as VIDEO_MAPPINGS

    # Combine all mappings
    all_mappings = {}
    all_mappings.update(LOAD_MAPPINGS)
    all_mappings.update(SEG_MAPPINGS)
    all_mappings.update(VIDEO_MAPPINGS)

    required_nodes = [
        'LoadSAM3Model',
        'SAM3Segmentation',
        'SAM3Grounding',
        'SAM3VideoSegmentation',
        'SAM3Propagate',
        'SAM3VideoOutput',
    ]

    for node in required_nodes:
        assert node in all_mappings, f'Missing node: {node}'

    print(f'[OK] All {len(required_nodes)} required nodes registered successfully')


@pytest.mark.unit
def test_node_display_names():
    """Test that all nodes have display names"""
    from nodes.load_model import NODE_CLASS_MAPPINGS as LOAD_MAPPINGS
    from nodes.load_model import NODE_DISPLAY_NAME_MAPPINGS as LOAD_DISPLAY
    from nodes.segmentation import NODE_CLASS_MAPPINGS as SEG_MAPPINGS
    from nodes.segmentation import NODE_DISPLAY_NAME_MAPPINGS as SEG_DISPLAY
    from nodes.sam3_video_nodes import NODE_CLASS_MAPPINGS as VIDEO_MAPPINGS
    from nodes.sam3_video_nodes import NODE_DISPLAY_NAME_MAPPINGS as VIDEO_DISPLAY

    # Combine all mappings
    all_mappings = {}
    all_mappings.update(LOAD_MAPPINGS)
    all_mappings.update(SEG_MAPPINGS)
    all_mappings.update(VIDEO_MAPPINGS)

    all_display = {}
    all_display.update(LOAD_DISPLAY)
    all_display.update(SEG_DISPLAY)
    all_display.update(VIDEO_DISPLAY)

    for node_name in all_mappings.keys():
        assert node_name in all_display, f'Missing display name for: {node_name}'

    print('[OK] All nodes have display names')


@pytest.mark.unit
def test_video_segmentation_node():
    """Test that SAM3VideoSegmentation node has expected parameters"""
    from nodes.sam3_video_nodes import NODE_CLASS_MAPPINGS

    video_seg = NODE_CLASS_MAPPINGS['SAM3VideoSegmentation']
    inputs = video_seg.INPUT_TYPES()

    # Check required inputs exist
    required = inputs.get('required', {})
    assert 'video_frames' in required, 'Missing video_frames input'
    assert 'prompt_mode' in required, 'Missing prompt_mode input'

    print(f'[OK] SAM3VideoSegmentation has {len(required)} required parameters')
    print(f'[OK] SAM3VideoSegmentation has {len(inputs.get("optional", {}))} optional parameters')


@pytest.mark.unit
def test_package_structure():
    """Test that required package files exist"""
    import os
    from pathlib import Path

    required_files = [
        '__init__.py',
        'nodes/__init__.py',
        'nodes/load_model.py',
        'nodes/segmentation.py',
        'nodes/sam3_video_nodes.py',
        'nodes/sam3_lib/model_builder.py',
    ]

    for file in required_files:
        path = Path(file)
        assert path.exists(), f'Missing required file: {file}'

    print('[OK] Package structure is valid')


@pytest.mark.unit
def test_node_categories():
    """Test that nodes are properly categorized"""
    from nodes import NODE_CLASS_MAPPINGS

    category_counts = {}

    for node_name, node_class in NODE_CLASS_MAPPINGS.items():
        category = getattr(node_class, 'CATEGORY', 'unknown')
        category_counts[category] = category_counts.get(category, 0) + 1

    # Verify we have SAM3 categories
    assert 'SAM3' in category_counts or any('SAM3' in c for c in category_counts.keys()), \
        'No SAM3 category found'

    print(f'[OK] Nodes organized in {len(category_counts)} categories:')
    for cat, count in sorted(category_counts.items()):
        print(f'  - {cat}: {count} nodes')


@pytest.mark.unit
def test_staged_segs_mask_expansion_mode():
    """Test that staged SEGS supports fixed pixel and crop ratio expansion."""
    from nodes.sam3_segs_nodes import SAM3StagedDetectSEGS

    inputs = SAM3StagedDetectSEGS.INPUT_TYPES()
    optional = inputs.get('optional', {})

    assert SAM3StagedDetectSEGS.RETURN_TYPES == (
        'SEGS',
        'SEGS',
        'SEGS',
        'SEGS',
        'SEGS',
    )
    assert SAM3StagedDetectSEGS.RETURN_NAMES == (
        'segs',
        'scope_segs',
        'search_segs',
        'raw_target_segs',
        'trimmed_target_segs',
    )
    assert 'mask_expansion' in optional, 'Missing mask_expansion input'
    assert optional['mask_expansion'][0] == 'INT'
    assert 'mask_expansion_mode' in optional, 'Missing mask_expansion_mode input'
    assert optional['mask_expansion_mode'][0] == ['pixels', 'crop_ratio']
    assert optional['mask_expansion_mode'][1]['default'] == 'pixels'
    assert 'mask_expansion_ratio' in optional, 'Missing mask_expansion_ratio input'
    assert optional['mask_expansion_ratio'][0] == 'FLOAT'
    assert optional['mask_expansion_ratio'][1]['step'] == 0.001


@pytest.mark.unit
def test_staged_segs_scope_accepts_multiple_concepts():
    """Test that staged SEGS documents comma-separated scopes and targets."""
    from nodes.sam3_segs_nodes import SAM3StagedDetectSEGS

    inputs = SAM3StagedDetectSEGS.INPUT_TYPES()
    required = inputs.get('required', {})

    assert 'scope' in required, 'Missing scope input'
    assert required['scope'][0] == 'STRING'
    assert 'comma-separated' in required['scope'][1]['tooltip']
    assert 'target' in required, 'Missing target input'
    assert required['target'][0] == 'STRING'
    assert 'comma-separated' in required['target'][1]['tooltip']


@pytest.mark.unit
def test_multi_concept_segs_mask_expansion_mode():
    """Test that multi-concept SEGS supports fixed pixel and crop ratio expansion."""
    from nodes.sam3_segs_nodes import SAM3MultiConceptGroundingSEGS

    inputs = SAM3MultiConceptGroundingSEGS.INPUT_TYPES()
    optional = inputs.get('optional', {})

    assert 'mask_expansion' in optional, 'Missing mask_expansion input'
    assert optional['mask_expansion'][0] == 'INT'
    assert 'mask_expansion_mode' in optional, 'Missing mask_expansion_mode input'
    assert optional['mask_expansion_mode'][0] == ['pixels', 'crop_ratio']
    assert optional['mask_expansion_mode'][1]['default'] == 'pixels'
    assert 'mask_expansion_ratio' in optional, 'Missing mask_expansion_ratio input'
    assert optional['mask_expansion_ratio'][0] == 'FLOAT'
    assert optional['mask_expansion_ratio'][1]['step'] == 0.001


@pytest.mark.unit
def test_crop_ratio_to_pixels_uses_shorter_crop_edge():
    """Test signed crop-ratio expansion conversion."""
    from nodes.sam3_segs_nodes import crop_ratio_to_pixels

    assert crop_ratio_to_pixels(0.05, [10, 20, 210, 120]) == 5
    assert crop_ratio_to_pixels(-0.05, [10, 20, 210, 120]) == -5
    assert crop_ratio_to_pixels(0.05, [0, 0, 80, 200]) == 4


@pytest.mark.unit
def test_parse_concepts_trims_empty_items():
    """Test comma-separated prompt parsing shared by concept nodes."""
    from nodes.sam3_segs_nodes import parse_concepts

    assert parse_concepts(' hand, foot , ,face ') == ['hand', 'foot', 'face']
    assert parse_concepts('') == []


@pytest.mark.unit
def test_staged_segs_detects_targets_for_each_scope():
    """Test that comma-separated staged scopes each feed target detection."""
    import torch
    from types import SimpleNamespace
    from nodes.sam3_segs_nodes import SAM3StagedDetectSEGS

    class FakeProcessor:
        def __init__(self):
            self.prompts = []

        def sync_device_with_model(self):
            pass

        def set_confidence_threshold(self, threshold):
            self.threshold = threshold

        def set_image(self, image):
            return {'size': image.size}

        def set_text_prompt(self, prompt, state):
            self.prompts.append(prompt)
            width, height = state['size']

            if prompt == 'hand':
                mask = torch.zeros((1, height, width), dtype=torch.float32)
                mask[0, 10:20, 10:20] = 1
                return {
                    'masks': mask,
                    'boxes': torch.tensor([[10, 10, 20, 20]], dtype=torch.float32),
                    'scores': torch.tensor([0.7], dtype=torch.float32),
                }

            if prompt == 'foot':
                mask = torch.zeros((1, height, width), dtype=torch.float32)
                mask[0, 22:32, 22:32] = 1
                return {
                    'masks': mask,
                    'boxes': torch.tensor([[22, 22, 32, 32]], dtype=torch.float32),
                    'scores': torch.tensor([0.9], dtype=torch.float32),
                }

            score = 0.9 if prompt == 'nail' else 0.8
            mask = torch.ones((1, height, width), dtype=torch.float32)
            return {
                'masks': mask,
                'boxes': torch.tensor([[0, 0, width, height]], dtype=torch.float32),
                'scores': torch.tensor([score], dtype=torch.float32),
            }

    processor = FakeProcessor()
    model = SimpleNamespace(
        processor=processor,
        sam3_wrapper=SimpleNamespace(device='cpu'),
        unpatch_model=lambda: None,
    )
    image = torch.zeros((1, 40, 40, 3), dtype=torch.float32)

    (
        segs,
        scope_segs,
        search_segs,
        raw_target_segs,
        trimmed_target_segs,
    ) = SAM3StagedDetectSEGS().segment(
        model,
        image,
        scope='hand, foot',
        target='nail',
        crop_factor=1.0,
        drop_size=1,
        offload_model=False,
    )

    assert processor.prompts == ['hand', 'foot', 'nail', 'nail']
    assert len(segs[1]) == 2
    assert [seg.label for seg in segs[1]] == ['nail', 'nail']
    assert [seg.bbox for seg in segs[1]] == [(22, 22, 32, 32), (10, 10, 20, 20)]
    assert [seg.label for seg in scope_segs[1]] == ['foot', 'hand']
    assert [seg.label for seg in search_segs[1]] == ['foot:search', 'hand:search']
    assert [seg.label for seg in raw_target_segs[1]] == ['nail', 'nail']
    assert [seg.label for seg in trimmed_target_segs[1]] == ['nail', 'nail']


@pytest.mark.unit
def test_staged_segs_detects_each_target_concept():
    """Test that comma-separated staged targets keep per-concept labels."""
    import torch
    from types import SimpleNamespace
    from nodes.sam3_segs_nodes import SAM3StagedDetectSEGS

    class FakeProcessor:
        def __init__(self):
            self.prompts = []

        def sync_device_with_model(self):
            pass

        def set_confidence_threshold(self, threshold):
            self.threshold = threshold

        def set_image(self, image):
            return {'size': image.size}

        def set_text_prompt(self, prompt, state):
            self.prompts.append(prompt)
            width, height = state['size']

            if prompt == 'hand':
                mask = torch.zeros((1, height, width), dtype=torch.float32)
                mask[0, 10:20, 10:20] = 1
                return {
                    'masks': mask,
                    'boxes': torch.tensor([[10, 10, 20, 20]], dtype=torch.float32),
                    'scores': torch.tensor([0.7], dtype=torch.float32),
                }

            score = 0.9 if prompt == 'nail' else 0.8
            mask = torch.ones((1, height, width), dtype=torch.float32)
            return {
                'masks': mask,
                'boxes': torch.tensor([[0, 0, width, height]], dtype=torch.float32),
                'scores': torch.tensor([score], dtype=torch.float32),
            }

    processor = FakeProcessor()
    model = SimpleNamespace(
        processor=processor,
        sam3_wrapper=SimpleNamespace(device='cpu'),
        unpatch_model=lambda: None,
    )
    image = torch.zeros((1, 40, 40, 3), dtype=torch.float32)

    (segs, _scope_segs, _search_segs, _raw_target_segs, _trimmed_target_segs) = SAM3StagedDetectSEGS().segment(
        model,
        image,
        scope='hand',
        target='nail, ring',
        crop_factor=1.0,
        drop_size=1,
        offload_model=False,
    )

    assert processor.prompts == ['hand', 'nail', 'ring']
    assert len(segs[1]) == 2
    assert [seg.label for seg in segs[1]] == ['nail', 'ring']
    assert [seg.bbox for seg in segs[1]] == [(10, 10, 20, 20), (10, 10, 20, 20)]
