from typing import List, Tuple, Dict, Any


DEFAULT_OBJ_BLACKLIST = {
    "<unk>", "right", "left", "line", "empty",
    "black", "green", "white", "blue", "red", "yellow", "brown", "orange", "pink", "purple", "gray", "grey",
}

def clean_objects_and_relations(
    objects: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
    max_relations: int = 120,
    obj_blacklist=DEFAULT_OBJ_BLACKLIST,
):
    # keep objects
    keep = []
    for i, o in enumerate(objects):
        label = str(o.get("label", "")).strip().lower()
        if label in obj_blacklist:
            continue
        if label == "":
            continue
        keep.append(i)

    if not keep:
        keep = list(range(len(objects)))

    old_to_new = {old: new for new, old in enumerate(keep)}

    new_objects = []
    for new_id, old_id in enumerate(keep):
        o = dict(objects[old_id])
        o["id"] = new_id
        new_objects.append(o)

    # filter relations by kept objects
    new_relations = []
    for r in relations:
        s = int(r["subject"])
        o = int(r["object"])
        if s in old_to_new and o in old_to_new:
            rr = dict(r)
            rr["subject"] = old_to_new[s]
            rr["object"] = old_to_new[o]
            new_relations.append(rr)

    # cap relations
    new_relations.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)
    new_relations = new_relations[:max_relations]

    return new_objects, new_relations, keep