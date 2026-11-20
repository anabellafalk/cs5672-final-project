def invert_category_mapping(ade_to_coco, ade_name_to_id):
    coco_to_ade = {}

    for ade_category, coco_categories in ade_to_coco.items():
        # Skip ADE20K categories without a COCO mapping
        if not coco_categories:
            continue

        # Skip categories that aren't in the ADE20K label mapping
        if ade_category not in ade_name_to_id:
            continue

        ade_id = ade_name_to_id[ade_category]

        # Add only COCO categories that have an ADE20K counterpart
        for coco_category in coco_categories:
            if coco_category in coco_to_ade:
                raise ValueError(
                    f"COCO category '{coco_category}' maps to multiple ADE20K categories"
                )

            coco_to_ade[coco_category] = ade_id

    return coco_to_ade