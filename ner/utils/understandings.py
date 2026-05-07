"""Structured spans from BIO tuples (from entity-extraction ner/utils/query_tagger.py)."""


def get_understandings(tagged_query_tuple_list):
    """
    tagged_query_tuple_list should be like:
    [('apple', 'B-product_type', 0.994), ('thrive', 'OTHER', -1.0)]
    """
    understandings = []
    terms = []
    scores = []
    label = "OTHER"
    index = ""
    for entity, tag, score in tagged_query_tuple_list:
        if tag == "OTHER":
            if len(terms):
                understandings.append(
                    {"phrase": " ".join(terms), "label": label, "conf": sum(scores) / len(scores)}
                )
                terms = []
                scores = []
            continue
        index, ilabel = tag.split("-")
        ilabel = ilabel.upper()
        if index == "I":
            terms.append(entity)
            scores.append(score)
        elif index == "B":
            if len(terms):
                understandings.append(
                    {"phrase": " ".join(terms), "label": label, "conf": sum(scores) / len(scores)}
                )
            terms = [entity]
            scores = [score]
            label = ilabel
    if index in ["I", "B"] and len(terms):
        understandings.append({"phrase": " ".join(terms), "label": label, "conf": sum(scores) / len(scores)})
    return understandings
