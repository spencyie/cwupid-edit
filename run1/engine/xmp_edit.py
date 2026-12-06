"""String-level edits of the top-level crs: attributes in an XMP packet, leaving everything else intact."""
import re

CRS_NS = 'http://ns.adobe.com/camera-raw-settings/1.0/'


def _top_tag(xmp: str):
    """Span of the opening tag of the rdf:Description that carries crs: attributes."""
    for m in re.finditer(r'<rdf:Description\b[^>]*>', xmp, re.S):
        if 'crs:' in m.group(0):
            return m.start(), m.end()
    raise ValueError('no crs Description')


def set_attrs(xmp: bytes, values: dict) -> bytes:
    """values: name -> str (set/insert) or None (remove). Names are crs: locals unless they contain ':'."""
    text = xmp.decode('utf-8')
    s, e = _top_tag(text)
    tag = text[s:e]
    for name, value in values.items():
        q = name if ':' in name else 'crs:' + name
        pat = re.compile(r'\s' + re.escape(q) + r'="[^"]*"')
        if value is None:
            tag = pat.sub('', tag)
        elif pat.search(tag):
            tag = pat.sub(f' {q}="{value}"', tag)
        else:
            close = '/>' if tag.endswith('/>') else '>'
            tag = tag[:-len(close)].rstrip() + f'\n   {q}="{value}"' + close
    return (text[:s] + tag + text[e:]).encode('utf-8')


def remove_element(xmp: bytes, local: str) -> bytes:
    """Remove a top-level crs:<local> child element (e.g. Look)."""
    text = xmp.decode('utf-8')
    text = re.sub(r'\s*<crs:%s\b[^>]*/>' % local, '', text, flags=re.S)
    text = re.sub(r'\s*<crs:%s\b.*?</crs:%s>' % (local, local), '', text, flags=re.S)
    return text.encode('utf-8')


def minimal_packet(values: dict) -> bytes:
    """Settings-only packet in the shape Lightroom writes (it ignored a bare packet without these headers)."""
    base = {'Version': '18.5.1', 'CompatibleVersion': '251920384', 'ProcessVersion': '15.4',
            'HasSettings': 'True', 'AlreadyApplied': 'False'}
    base.update(values)
    attrs = '\n   '.join(f'crs:{k}="{v}"' for k, v in base.items())
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, 0000/00/00-00:00:00        ">\n'
            ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
            f'  <rdf:Description rdf:about=""\n    xmlns:crs="{CRS_NS}"\n   {attrs}/>\n'
            ' </rdf:RDF>\n</x:xmpmeta>\n').encode('utf-8')
