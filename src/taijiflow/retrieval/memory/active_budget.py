"""Schedule questions without seeing target labels or future answers."""



def requests(memory,aliases,people,budget,*,select_person=True,verify=False,focus=False,adaptive=False):
    """Answer each yielded question with memory.teach before requesting the next.

    With focus enabled, after coverage and queued checks, keep asking about
    the last alias until its top posterior reaches the memory threshold or
    the round runs out of questions. This also allows the unknown hypothesis.

    Adaptive mode includes verification and focus. In a burst, recheck
    still-confident old bindings after two contradictory answers.

    Supply a shuffled roster for unbiased tie-breaking. Changes to facts or
    rosters should start a fresh round. The caller controls the feedback source.
    """
    aliases = tuple(dict.fromkeys(aliases))
    people = tuple(dict.fromkeys(people))
    if type(budget) is not int or budget<0 or not aliases or not people:
        raise ValueError('expected nonempty rosters and a nonnegative integer budget')
    for alias in aliases:
        memory.pool(alias)
    available = []
    for person in people:
        values = memory.snapshot(person)
        if not values:
            continue
        if memory.feedback_bytes is not None:
            size = len(memory._pack(memory.cities[0],values))
            if size>memory.feedback_bytes:
                continue
        available.append(person)
    if not available:
        return
    if adaptive:
        verify = focus = True
    checked = 0
    burst = False
    retry = []
    pending = []
    scores = {}
    states = {}
    def priority(alias):
        # Teaching one alias can evict evidence belonging to another.
        snapshot = tuple(memory._records.get(alias,{}).values())
        if states.get(alias)!=snapshot:
            states[alias] = snapshot
            scores[alias] = 1-max(memory.posterior(alias).values())
        return scores[alias]

    last = None
    for step in range(budget):
        if adaptive and step==len(aliases):
            # Two standard deviations above expected independent noise.
            mean = checked*memory.error
            burst = len(pending)>mean+2*(mean*(1-memory.error))**.5
        reviewing = False
        # Check every alias once before allocating follow-ups to uncertain ones.
        if step<len(aliases):
            alias = aliases[step]
        elif pending:
            alias = pending.pop(0)
            reviewing = burst
        elif retry:
            alias = retry.pop(0)
        elif focus and last is not None and max(memory.posterior(last).values())<memory.threshold:
            alias = last
        else:
            alias = max(aliases,key=priority)
        last = alias
        offset = step%len(available)
        roster = available[offset:]+available[:offset]
        person = memory.suggest(alias,roster) if select_person else None
        if person is None:
            # Prefer a profile not yet represented, otherwise refresh the oldest.
            rows = memory._records.get(alias,{})
            person = next((n for n in roster if n not in rows),None)
            if person is None:
                person = next(n for n in rows if n in roster)
        # Recheck an unexpected observation once, even if the old belief is strong.
        previous = memory.candidates.get(alias)
        if verify and (step<len(aliases) or reviewing) and previous:
            expected = memory.data.get((person,next(iter(previous))))
            prediction = memory._codes.get(expected)
        else:
            prediction = None
        yield alias,person,f"Where is the {alias} of {person}?"
        if prediction is not None:
            checked += 1
            rec = memory._records.get(alias,{}).get(person)
            if rec and memory._fields(rec)[0]!=prediction:
                if reviewing:
                    if memory.candidates.get(alias)==previous:
                        retry.append(alias)
                else:
                    pending.append(alias)
