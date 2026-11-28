"""Two-call one-shot CoT prompt templates adapted from the supplied baseline."""

def mark_event_context(words: list[str], events: list[list[int]]) -> str:
    """Mark source/target token spans in CoT context, including discontinuous spans.

    Each contiguous segment of a discontinuous event gets its own marker pair.
    This function is CoT-specific; it does not modify or import Vanilla code.
    """
    if len(events) != 2 or not all(isinstance(span, list) and span for span in events):
        raise ValueError("Expected two non-empty event spans")

    normalized: list[list[int]] = []
    for span in events:
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(words) for i in span):
            raise ValueError(f"Event span index out of range: {span}")
        indices = sorted(set(span))
        normalized.append(indices)
    if set(normalized[0]) & set(normalized[1]):
        raise ValueError("Source and target event spans overlap")

    insertions: dict[int, list[str]] = {}
    for label, indices in (("source", normalized[0]), ("target", normalized[1])):
        segments: list[list[int]] = []
        current: list[int] = []
        for idx in indices:
            if current and idx != current[-1] + 1:
                segments.append(current)
                current = []
            current.append(idx)
        if current:
            segments.append(current)
        for segment in segments:
            insertions.setdefault(segment[0], []).append(f"<{label} event>")
            insertions.setdefault(segment[-1] + 1, []).append(f"</{label} event>")

    marked = list(words)
    for position in sorted(insertions, reverse=True):
        marked[position:position] = insertions[position]
    return " ".join(marked)



def cot_question(source: str, target: str) -> str:
    return f"Question: Is there a causal relationship between {source} and {target}. Let's think step by step?"

ONE_SHOT_COT_PROMPT = '''\nPlease answer the question by thinking step by step.\n###\nFor example:\n####\nText: Forecasters say the picture will get worse because more rains are on the way .  \nSource: rains\nTarget: get\nQuestion: Is there a causal relationship between rains and get, Let's think step by step?\nAnswer:\nStep 1: The sentence says "Forecasters say the picture will get worse because more rains are on the way".\nStep 2: The sentence implies that the rains will cause the picture to get worse.\nStep 3: So there is a causal relationship between rains and get.\n\n####\nText: The projection sent Anheuser shares plunging $ 4.375 in New York Stock Exchange composite trading yesterday .  \nSource: predicting\nTarget: disappointments\nQuestion: Is there a causal relationship between predicting  and disappointments, Let's think step by step?\nAnswer:Step 1: The projection sent Anheuser shares plunging $ 4.375 in New York Stock Exchange composite trading yesterday .\n\nStep 2: The projection is the cause of the plunging.\n\nStep 3: So the answer is causal.\n\n####\nText: Although the government said the economy grew an estimated 2.5 % in the third quarter , in line with expectations , analysts are increasingly predicting much more sluggish growth -- and therefore more corporate earnings disappointments -- for the fourth quarter .\nSource: projection\nTarget: plunging\nQuestion: Is there a causal relationship between projection  and plunging, Let's think step by step?\nAnswer:Step 1: Predicting is the cause of disappointments.\nStep 2: The government said the economy grew an estimated 2.5 % in the third quarter , in line with expectations , analysts are increasingly predicting much more sluggish growth -- and therefore more corporate earnings disappointments -- for the fourth quarter .\nStep 3: Therefore, the final answer is causal.\n\n####\nText: Officials in California are warning residents that oncoming rains will cause dangerous and unpredictable landslides .\nSource: rains\nTarget: landslides\nQuestion: Is there a causal relationship between rains  and landslides, Let's think step by step?\nAnswer:Step 1: Rains can cause landslides.\nStep 2: Landslides can be caused by other factors besides rains.\nStep 3: Therefore, the relationship between rains and landslides is causal.\n\n####\nText: StatesWest Airlines , Phoenix , Ariz . , said it withdrew its offer to acquire Mesa Airlines because the Farmington , N.M., carrier did n\'t respond to its offer by the close of business yesterday , a deadline StatesWest had set for a response . \nSource: respond\nTarget: withdrew\nQuestion: Is there a causal relationship between respond  and withdrew, Let's think step by step?\nAnswer:Yes. The text states that StatesWest withdrew its offer to acquire Mesa Airlines because the Farmington, N.M., carrier didn't respond to its offer by the close of business yesterday. So the response of Mesa Airlines caused StatesWest to withdraw its offer.\n\n####\nText: That , he said , is why Unisys is overhauling its whole business : It needs to prepare for a world in which profit margins will be lower than computer companies have been used to . \nSource: needs\nTarget: overhauling\nQuestion: Is there a causal relationship between needs  and overhauling, Let's think step by step?\nAnswer:Step 1: The source is "needs" and the target is "overhauling".\nStep 2: The source is a reason for the target.\nStep 3: The source is a cause for the target.\nStep 4: The answer is causal.\n\n####\nText: In addition , Unisys set up an unspecified reserve -- apparently $ 60 million to $ 70 million -- to cover the minimum amount it will have to pay the government because of its involvement in the defense-procurement scandal . \nSource: involvement\nTarget: pay\nQuestion: Is there a causal relationship between involvement  and pay, Let's think step by step?\nAnswer:Step 1: Involvement is the cause of pay.\nStep 2: The government will pay Unisys because of its involvement in the defense-procurement scandal.\nStep 3: Therefore, there is a causal relationship between involvement and pay.\n\n####\nText: That would be a huge problem if it were to continue , because Unisys is betting its business on the assumption that customers want to move away from using operating systems that run on only one manufacturer \'s equipment and toward systems -- mainly Unix -- that work on almost anyone \'s machines . \nSource: betting\nTarget: problem\nQuestion: Is there a causal relationship between betting and problem, Let's think step by step?\nAnswer:Step 1: The text states that "Unisys is betting its business on the assumption that customers want to move away from using operating systems that run on only one manufacturer \'s equipment and toward systems -- mainly Unix -- that work on almost anyone \'s machines".\n\nStep 2: The text also states that "That would be a huge problem if it were to continue".\n\nStep 3: So, if Unisys\'s business is betting on the assumption that customers want to move away from using operating systems that run on only one manufacturer \'s equipment and toward systems -- mainly Unix -- that work on almost anyone \'s machines, and if that assumption is wrong, then Unisys\'s business will be in trouble.\n\nStep 4: So, there is a causal relationship between betting and problem.\n'''
FORMAL_PROMPT = 'Please you JUST answer me like {"Answer":"Yes"} or {"Answer":"No"}, in the format of JSON {"Answer":" "}.'


def build_reasoning_prompt(context: str, source: str, target: str) -> str:
    input_eci = f"Text: {context}\n Source: {source}\n Target: {target}\n"
    return ONE_SHOT_COT_PROMPT + "###\n" + input_eci + cot_question(source, target)


def build_formalization_prompt(context: str, source: str, target: str, reasoning: str) -> str:
    input_eci = f"Text: {context}\n Source: {source}\n Target: {target}\n"
    question = cot_question(source, target)
    return f"# Question:{input_eci + question}\n<response>{reasoning}<response>\n\n# {FORMAL_PROMPT}\n"
