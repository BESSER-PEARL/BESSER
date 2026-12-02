"""User-profile JSON downloads exercise the real HTTP response body."""

import io
import json
import zipfile

import pytest


def _user(node_id, name, rows, **data):
    return {'id': node_id, 'type': 'UserModelName', 'position': {'x': 0, 'y': 0},
            'data': {'name': name, 'classId': None, 'className': 'User', 'attributes': rows, 'methods': [], **data}}


def _users(*nodes):
    return {'version': '4.0.0', 'type': 'UserDiagram', 'nodes': list(nodes), 'edges': []}


@pytest.mark.parametrize('count', [1, 2])
def test_user_profile_download_contains_generated_json(client, count):
    nodes = [
        _user(f'user-{i}', f'user_{i}', [{
            'id': f'name-{i}', 'name': f'name = Person{i}', 'attributeOperator': '==',
            'personalization': {'content': {'adaptContentToUserProfile': True}},
        }], personalization={'presentation': {'language': f'language_{i}'},
                             'gui': {'modality': {'readAloud': True}}})
        for i in range(1, count + 1)
    ]
    response = client.post('/besser_api/generate-output', json={
        'title': 'Profiles', 'generator': 'jsonobject', 'model': _users(*nodes),
    })
    assert response.status_code == 200, response.text
    assert response.content
    if count == 1:
        document = response.json()
        assert document['model']['class'] == 'User'
        assert document['personalizationRules'][0]['rules']['gui']['modality']['readAloud'] is True
        assert document['personalizationRules'][1]['source'] == 'attribute'
    else:
        assert response.headers['content-type'].startswith('application/zip')
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
            assert len(names) == count
            for name in names:
                document = json.loads(archive.read(name))
                assert document['model']['class'] == 'User'
                expected = 'language_1' if 'Person1' in name else 'language_2'
                assert document['personalizationRules'][0]['rules']['presentation']['language'] == expected
                assert document['personalizationRules'][1]['rules']['content']['adaptContentToUserProfile'] is True


def test_download_keeps_rules_captured_before_editor_merges_profile_boxes(client):
    captured = [
        {'source': 'box', 'elementId': 'before-merge-1', 'className': 'Personal_Information',
         'rules': {'presentation': {'font': 'serif'}}},
        {'source': 'box', 'elementId': 'before-merge-2', 'className': 'Personal_Information',
         'rules': {'gui': {'presentation': {'size': 20}}}},
    ]
    response = client.post('/besser_api/generate-output', json={
        'title': 'Profile', 'generator': 'jsonobject',
        'model': _users(_user('root', 'user_1', [], profilePersonalizationRules=captured)),
    })
    assert response.status_code == 200, response.text
    assert response.json()['personalizationRules'] == captured
