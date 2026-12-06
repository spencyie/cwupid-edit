"""Count the complete finite public geometry program, including its warp."""
from policy_masks_v3 import definitions,point_count


def geometry_point_budget(calls,receipt=None):
    specs,_=definitions(calls)
    mask_points=sum(point_count(spec) for spec in specs.values())
    warp_points=4 if any(call['op']=='warp' for call in calls) else 0
    result={'mask_points':mask_points,'warp_points':warp_points,'total':mask_points+warp_points}
    actual=(receipt or {}).get('geometry_point_budget')
    if actual is not None:
        if any(actual[key]!=value for key,value in result.items()):
            raise ValueError('saved geometry accounting differs from actual executor receipt')
        result['limit']=actual['limit']
    return result
