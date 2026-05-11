import pandas as pd
import re

def extract_features(payload):
    features = {
        'length': len(str(payload)),
        'has_script': 1 if 'script' in str(payload).lower() else 0,
        'has_alert': 1 if 'alert' in str(payload).lower() else 0,
        'has_cookie': 1 if 'cookie' in str(payload).lower() else 0, # Foco em exfiltração
        'special_chars': len(re.findall(r'[<>/(){}\[\]=]', str(payload))),
        'has_src_onerror': 1 if any(x in str(payload).lower() for x in ['src', 'onerror', 'onload']) else 0
    }
    return list(features.values())