#-*- coding: utf-8 -*-

def __bool(var):
    if type(var) == bool:
        return var
    else:
        if var is None or var.lower() == 'off' or var.lower() == 'false' or var.lower() == '0':
            return False
        else:
            return True


def gen_type_convert_funcs(var):
    if type(var) == str:
        return lambda x: str(x)
    elif type(var) == bool:
        return lambda x: __bool(x)
    elif type(var) == int:
        return lambda x: int(float(x))
    elif type(var) == float:
        return lambda x: float(x)
    elif type(var) == list:
        if len(var) > 0:
            sonfunc = gen_type_convert_funcs(var[0])
            return lambda x: [sonfunc(tt) for tt in x.split('|')]
        else:
            return lambda x: x.split('|')
    else:
        return lambda x: str(x)


def strip_dict_key_prefix(input_dict, prefix='feature_'):
    """
    Strip the prefix from the keys of the input dict.

    Args:
        input_dict: The input dict.
        prefix: The prefix to be stripped.

    Returns: The dict with the prefix stripped.
    """

    renamed_dict = {}
    for key, val in input_dict.iteritems():
        if key.startswith(prefix):
            renamed_dict[key[len(prefix):]] = val
        else:
            renamed_dict[key] = val
    return renamed_dict


def strip_str_prefix(input_str, prefix=""):
    if input_str.startswith(prefix):
        return input_str[len(prefix):]
    else:
        return input_str