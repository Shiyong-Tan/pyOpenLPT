"""Read geometry-independent tracking result paths and CSV layouts."""
import os
import re


def config_value(line):
    return line.partition('#')[0].strip()


def config_sections(lines):
    """Locate runtime inputs in both Settings-exported and native positional configs."""
    headers = {
        'number of cameras': 'count', 'camera file path': 'cameras',
        'image file path': 'images', 'output folder path': 'output',
        'object types': 'types', 'stb config files': 'configs',
    }
    sections = {}
    current = None
    values = []
    for index, line in enumerate(lines):
        text = line.strip()
        if text.startswith('#'):
            label = text.lstrip('# ').lower()
            current = next((key for header, key in headers.items() if label.startswith(header)), None)
        elif text:
            values.append(index)
            if current:
                sections.setdefault(current, []).append(index)
    if (len(values) < 4 or not re.fullmatch(r'-?\d+\s*,\s*-?\d+', config_value(lines[values[0]]))
            or not config_value(lines[values[3]]).isdigit()):
        return sections
    n = int(config_value(lines[values[3]]))
    first_output = 6 + 2 * n
    if n < 1 or len(values) <= first_output + 1:
        return {}
    types = config_value(lines[values[first_output + 1]]).split(',')
    resume = first_output + 2 + len(types)
    return dict(count=values[3:4], cameras=values[4:4+n], images=values[4+n:4+2*n],
                output=values[first_output:first_output+1], types=values[first_output+1:first_output+2],
                configs=values[first_output+2:resume])


def result_context(project, selected=None):
    """Resolve one output selection and the configured object types for its consumers."""
    project = os.path.abspath(project)
    config = os.path.join(project, 'config.txt')
    types = ()
    configured = ''
    if os.path.isfile(config):
        with open(config, encoding='utf-8-sig') as stream:
            lines = stream.readlines()
        sections = config_sections(lines)
        if sections.get('output'):
            configured = config_value(lines[sections['output'][0]])
        if sections.get('types'):
            types = tuple(t.strip() for t in config_value(lines[sections['types'][0]]).split(','))
    return configured_input(project, selected or configured or 'Results'), types


def configured_input(project, value):
    """Resolve an OpenLPT path on the host that reads the run configuration."""
    return os.path.normpath(os.path.join(project, value))


def csv_has_radius(header, fallback):
    if len(header) > 5:
        field = re.sub(r'[^a-z0-9]', '', header[5].lower())
        if field.startswith(('r3d', 'radius', 'worldr')):
            return True
        if field.startswith(('cam', 'x', 'u')):
            return False
    return fallback
