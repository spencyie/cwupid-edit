"""Read top-level crs: settings and the profile Look name from an XMP packet."""
import re
import xml.etree.ElementTree as ET

RDF = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
CRS = '{http://ns.adobe.com/camera-raw-settings/1.0/}'


def top_level(xmp_bytes):
    root = ET.fromstring(xmp_bytes)
    for d in root.iter(RDF + 'Description'):
        if any(k.startswith(CRS) for k in d.attrib):
            return {k[len(CRS):]: v for k, v in d.attrib.items() if k.startswith(CRS)}
    return {}


def look_name(xmp_bytes):
    m = re.search(rb'<crs:Look>\s*<rdf:Description[^>]*?crs:Name="([^"]*)"', xmp_bytes)
    return m.group(1).decode() if m else None


def num(v, default=None):
    try:
        return float(str(v).replace('+', ''))
    except (TypeError, ValueError):
        return default
