mediator_system = "You are an expert in Entity Extraction. You are good at extracting entities associated with source event and target event from the context text given to you. Note that the associated entities are at word level."
def mediator(source, target, text):
    prompt =f'''
 "text": {text}
"source event": {source},
"target event": {target},   
Question: Please give the entity that the source event and target event are related to.
###
Please follow the following process to answer the  Question:

        - Subquestion 1:Please search for all events or entities associated with the event "{source}" from "{text}", except the event "{source}" itself.
        - Answer to subquestion 1:(answer me at word level, such as "stay", "begged", "locked up","John","person".)

        - Subquestion 2:Please search for all events or entities associated with the event "{target}" from "{text}", except the event "{target}" itself.
        - Answer to subquestion 2:(answer me at word level, such as "stay", "begged", "locked up","John","person".)

        - Subquestion 3:Please find all events or entities in '{text}' that are associated with event '{source}' and event '{target}', except event '{source}' and event '{target}' themselves.
        - Answer to subquestion 3:(answer me at word level, such as "stay", "begged", "locked up","John","person".)

        - Subquestion 4: According to the previous Subquestion 3, if there are entities associated with event '{source}' and event '{target}', except event '{source}' and event '{target}' themselves, list them as the final answer. If they do not exist, the list is empty.
        - Answer to subquestion 4: (write it only in the final output format below)

###
Final output format: your final answer must be the last line of your reply, exactly one JSON object and nothing after it:
{{"Mediator": ["Entity 1", "Entity 2"]}} if related entities exist, or {{"Mediator": []}} if none.
    '''
    return prompt

mediator_formal = '''Your final answer must be the last line of your reply, exactly one JSON object and nothing after it: {"Mediator": ["entity 1", "entity 2"]} if related entities exist, or {"Mediator": []} if none.'''