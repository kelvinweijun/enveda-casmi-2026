"""Reserve positions for independently competitive outside-pool candidates."""


def joint_slots(parent,joint,external,confidence,policy='alternate'):
    if confidence>=.90 or not parent or not joint:
        return parent
    # Keep all existing candidates in their original order except the promoted
    # outsiders. A new outside candidate can displace a trailing guess.
    if policy=='replace':
        return (joint+[k for k in parent if k not in joint])[:25]
    if policy=='retain':
        return [parent[0]]+[k for k in dict.fromkeys(joint+parent) if k!=parent[0]][:24]
    result=parent.copy()
    last=0
    for j,key in enumerate(joint):
        if key not in external or key==parent[0]:
            continue
        if policy=='alternate':
            pos=max(j,1,last+2 if last else 1)
        elif policy=='sparse':
            pos=max(j,2,last+3 if last else 2)
        elif policy=='dense':
            pos=max(j,last+1)
        else:
            raise ValueError('Unknown placement rule')
        if pos>=25:
            break
        current=result.index(key) if key in result else len(result)
        if current>pos:
            if key in result:
                result.remove(key)
            result.insert(pos,key)
            result=result[:25]
        last=pos
    return result
