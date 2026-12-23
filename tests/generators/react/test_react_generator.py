import json
import os
import pytest
import json
import io
import wave
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
from besser.BUML.metamodel.structural import (
    AssociationClass, Class, DomainModel, Property, StringType, IntegerType, FloatType,
    BinaryAssociation, Multiplicity, Enumeration, EnumerationLiteral, BooleanType
)
from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text, DataBinding
from besser.BUML.metamodel.gui.dashboard import Map, MapLayer, MapLayerType, Table, FieldColumn
import besser.generators.react
from besser.generators.react import ReactGenerator


@pytest.fixture
def domain_model():
    """Create a minimal domain model for testing."""
    name_prop = Property(name="name", type=StringType)
    age_prop = Property(name="age", type=IntegerType)
    person = Class(name="Person", attributes={name_prop, age_prop})

    title_prop = Property(name="title", type=StringType)
    task = Class(name="Task", attributes={title_prop})

    person_end = Property(name="person_end", type=person, multiplicity=Multiplicity(1, 1))
    task_end = Property(name="task_end", type=task, multiplicity=Multiplicity(0, "*"))
    assoc = BinaryAssociation(name="PersonTask", ends={person_end, task_end})

    model = DomainModel(
        name="TestModel",
        types={person, task},
        associations={assoc},
    )
    return model


@pytest.fixture
def gui_model():
    """Create a minimal GUI model for testing."""
    text1 = Text(name="welcome_text", content="Hello World")
    screen1 = Screen(
        name="Home",
        description="Main page",
        view_elements={text1},
        is_main_page=True,
    )
    module1 = Module(name="MainModule", screens={screen1})
    gui = GUIModel(
        name="TestGUI",
        package="com.test",
        versionCode="1",
        versionName="1.0",
        modules={module1},
        description="Test GUI model",
    )
    return gui


def test_react_generator_instantiation(domain_model, gui_model):
    """Test that the ReactGenerator can be instantiated."""
    generator = ReactGenerator(model=domain_model, gui_model=gui_model)
    assert generator is not None
    assert generator.gui_model is gui_model


def test_generated_read_aloud_synthesizes_final_text_without_preview_cache(domain_model, gui_model, tmp_path):
    from besser.generators.gui.tts.base import SpeechAudio
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(24000)
        stream.writeframes(b'\x00\x00' * 100)
    text = next(iter(next(iter(next(iter(gui_model.modules)).screens)).view_elements))
    text.content = 'Hello World everyone'
    text.custom_attributes = {'data-besser-read-aloud': 'true', 'data-besser-audio': json.dumps({'text': 'Legacy cached text', 'assetId': 'a' * 64})}
    provider = SimpleNamespace(configuration={'provider': 'fake', 'model': 'fake'}, text2speech=MagicMock(return_value=SpeechAudio(audio.getvalue())))
    generator = ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app'),
                               read_aloud_audio=True)
    with patch('besser.generators.gui.tts.create_text2speech', return_value=provider): generator.generate()
    page = next((tmp_path / 'app' / 'src' / 'pages').glob('*.tsx')).read_text(encoding='utf-8')
    assert '<ReadAloud' in page
    assert 'import.meta.env.BASE_URL' in page
    assert next((tmp_path / 'app' / 'public' / 'audio').glob('*.wav')).read_bytes() == audio.getvalue()
    assert (tmp_path / 'app' / 'src' / 'components' / 'runtime' / 'ReadAloud.tsx').exists()
    text.content = 'Read the new instructions carefully.'
    generator = ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'stale'),
                               read_aloud_audio=True)
    with patch('besser.generators.gui.tts.create_text2speech', return_value=provider): generator.generate()
    page = next((tmp_path / 'stale' / 'src' / 'pages').glob('*.tsx')).read_text(encoding='utf-8')
    assert '<ReadAloud' in page
    assert provider.text2speech.call_args.args[0] == text.content


def _read_aloud_text(gui_model, content='Hello World everyone'):
    text = next(iter(next(iter(next(iter(gui_model.modules)).screens)).view_elements))
    text.content = content
    text.custom_attributes = {'data-besser-read-aloud': 'true'}
    return text


def test_read_aloud_without_tts_key_raises_so_the_caller_can_ask(domain_model, gui_model, tmp_path, monkeypatch):
    from besser.generators.gui.gui_audio import ReadAloudAudioError
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('BESSER_GUI_TTS_PROVIDER', raising=False)
    _read_aloud_text(gui_model)
    with pytest.raises(ReadAloudAudioError):
        ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app'),
                       read_aloud_audio=True).generate()


def test_read_aloud_audio_can_be_skipped_without_any_tts_call(domain_model, gui_model, tmp_path):
    _read_aloud_text(gui_model)
    with patch('besser.generators.gui.tts.create_text2speech') as create:
        ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app'),
                       read_aloud_audio=False).generate()
    create.assert_not_called()
    page = next((tmp_path / 'app' / 'src' / 'pages').glob('*.tsx')).read_text(encoding='utf-8')
    assert '<ReadAloud' not in page and 'Hello World everyone' in page


def test_read_aloud_page_over_the_cap_is_refused_before_any_tts_call(domain_model, gui_model, tmp_path):
    from besser.generators.gui.gui_audio import MAX_AUDIO_CHARS, ReadAloudAudioError
    _read_aloud_text(gui_model, 'word ' * (MAX_AUDIO_CHARS // 5 + 10))
    provider = SimpleNamespace(configuration={'provider': 'fake'}, text2speech=MagicMock())
    with patch('besser.generators.gui.tts.create_text2speech', return_value=provider):
        with pytest.raises(ReadAloudAudioError, match='too much read-aloud text'):
            ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app'),
                           read_aloud_audio=True).generate()
    provider.text2speech.assert_not_called()


def test_react_generator_generate(domain_model, gui_model, tmpdir):
    """Test that generate() runs without errors and produces output files."""
    output_dir = tmpdir.mkdir("output")
    generator = ReactGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    # Verify the output directory has content
    generated_files = []
    for root, dirs, files in os.walk(str(output_dir)):
        for f in files:
            generated_files.append(os.path.join(root, f))

    assert len(generated_files) > 0, "ReactGenerator should produce output files"


def test_react_generator_creates_src_directory(domain_model, gui_model, tmpdir):
    """Test that the generator creates src directory with pages."""
    output_dir = tmpdir.mkdir("output")
    generator = ReactGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    src_dir = os.path.join(str(output_dir), "src")
    assert os.path.isdir(src_dir), "ReactGenerator should create a src directory"

    pages_dir = os.path.join(src_dir, "pages")
    assert os.path.isdir(pages_dir), "ReactGenerator should create a src/pages directory"

    # Check that at least one page TSX file was generated
    page_files = [f for f in os.listdir(pages_dir) if f.endswith(".tsx")]
    assert len(page_files) > 0, "At least one page component should be generated"


def test_react_generator_creates_app_tsx(domain_model, gui_model, tmpdir):
    """Test that App.tsx is generated for routing."""
    output_dir = tmpdir.mkdir("output")
    generator = ReactGenerator(
        model=domain_model,
        gui_model=gui_model,
        output_dir=str(output_dir),
    )
    generator.generate()

    app_tsx = os.path.join(str(output_dir), "src", "App.tsx")
    assert os.path.isfile(app_tsx), "App.tsx should be generated"

    with open(app_tsx, "r", encoding="utf-8") as f:
        content = f.read()

    assert "Route" in content, "App.tsx should contain routing configuration"


# ---------------------------------------------------------------------------
# Map component React generator tests
# ---------------------------------------------------------------------------

@pytest.fixture
def map_domain_model():
    """Domain model with a Location class for map binding tests."""
    lat_prop = Property(name="latitude", type=FloatType)
    lng_prop = Property(name="longitude", type=FloatType)
    name_prop = Property(name="store_name", type=StringType)
    location = Class(name="Location", attributes={lat_prop, lng_prop, name_prop})
    return DomainModel(name="MapModel", types={location}), location, lat_prop, lng_prop, name_prop


@pytest.fixture
def map_gui_model(map_domain_model):
    """GUI model containing a Map component with a points layer."""
    _, location_cls, lat_p, lng_p, name_p = map_domain_model
    layer = MapLayer(
        name="stores",
        layer_type=MapLayerType.points,
        data_binding=DataBinding(name="loc_binding", domain_concept=location_cls),
        latitude_field=lat_p,
        longitude_field=lng_p,
        label_field=name_p,
    )
    map_comp = Map(
        name="StoreMap",
        title="Store Locations",
        center_latitude=51.5,
        center_longitude=-0.09,
        zoom=12,
        layers=[layer],
    )
    screen = Screen(
        name="MapPage",
        description="Map screen",
        view_elements={map_comp},
        is_main_page=True,
    )
    module = Module(name="MapModule", screens={screen})
    return GUIModel(
        name="MapApp",
        package="com.test.map",
        versionCode="1",
        versionName="1.0",
        modules={module},
        description="Map GUI",
    )


def test_react_map_generates_without_error(map_domain_model, map_gui_model, tmpdir):
    """ReactGenerator runs without errors for a model containing a Map."""
    domain, *_ = map_domain_model
    output_dir = tmpdir.mkdir("map_output")
    generator = ReactGenerator(model=domain, gui_model=map_gui_model,
                                output_dir=str(output_dir))
    generator.generate()
    all_files = []
    for root, _, files in os.walk(str(output_dir)):
        all_files.extend(os.path.join(root, f) for f in files)
    assert len(all_files) > 0


def test_react_map_block_file_exists(map_domain_model, map_gui_model, tmpdir):
    """MapBlock.tsx runtime component is present in the generated output."""
    domain, *_ = map_domain_model
    output_dir = tmpdir.mkdir("map_output2")
    generator = ReactGenerator(model=domain, gui_model=map_gui_model,
                                output_dir=str(output_dir))
    generator.generate()

    map_block = None
    for root, _, files in os.walk(str(output_dir)):
        for f in files:
            if f == "MapBlock.tsx":
                map_block = os.path.join(root, f)
    assert map_block is not None, "MapBlock.tsx should be in the generated output"


def test_react_map_page_contains_mapblock(map_domain_model, map_gui_model, tmpdir):
    """The generated page TSX imports and uses <MapBlock>."""
    domain, *_ = map_domain_model
    output_dir = tmpdir.mkdir("map_output3")
    generator = ReactGenerator(model=domain, gui_model=map_gui_model,
                                output_dir=str(output_dir))
    generator.generate()

    pages_dir = os.path.join(str(output_dir), "src", "pages")
    page_files = [f for f in os.listdir(pages_dir) if f.endswith(".tsx")]
    assert page_files, "At least one page TSX should be generated"

    page_content = ""
    for pf in page_files:
        with open(os.path.join(pages_dir, pf), "r", encoding="utf-8") as f:
            page_content += f.read()

    assert "MapBlock" in page_content, "MapBlock should be referenced in the generated page"


def test_react_map_leaflet_in_package_json(map_domain_model, map_gui_model, tmpdir):
    """leaflet deps are present in package.json when the model contains a Map."""
    domain, *_ = map_domain_model
    output_dir = tmpdir.mkdir("map_output4")
    generator = ReactGenerator(model=domain, gui_model=map_gui_model,
                                output_dir=str(output_dir))
    generator.generate()

    pkg_json_path = os.path.join(str(output_dir), "package.json")
    assert os.path.isfile(pkg_json_path), "package.json must be generated"
    with open(pkg_json_path, "r", encoding="utf-8") as f:
        pkg = json.load(f)

    deps = pkg.get("dependencies", {})
    assert "leaflet" in deps, "leaflet must be in package.json dependencies"
    assert "react-leaflet" not in deps, "react-leaflet (Hippocratic-2.1) must NOT be shipped"
    assert "leaflet.heat" in deps, "leaflet.heat must be in package.json dependencies"
    assert "@types/leaflet" in pkg.get("devDependencies", {}), "@types/leaflet must be in devDependencies"


def test_react_no_map_no_leaflet_deps(domain_model, gui_model, tmpdir):
    """leaflet deps and MapBlock.tsx are absent when the model has no Map component."""
    output_dir = tmpdir.mkdir("map_output5")
    generator = ReactGenerator(model=domain_model,
                                gui_model=gui_model,
                                output_dir=str(output_dir))
    generator.generate()

    with open(os.path.join(str(output_dir), "package.json"), "r", encoding="utf-8") as f:
        pkg = json.load(f)
    assert "leaflet" not in pkg.get("dependencies", {})
    assert "@types/leaflet" not in pkg.get("devDependencies", {})
    assert not os.path.isfile(
        os.path.join(str(output_dir), "src", "components", "runtime", "MapBlock.tsx")
    ), "MapBlock.tsx must not be generated without a Map component"


# ---------------------------------------------------------------------------
# Association class attributes in the create/edit form
# ---------------------------------------------------------------------------

def _build_booking_models(with_association_class: bool):
    """Booking -- Room N:M model with a table page, optionally with an association class."""
    reference = Property(name="reference", type=StringType)
    booking = Class(name="Booking", attributes={reference})

    number = Property(name="number", type=StringType, is_id=True)
    room = Class(name="Room", attributes={number})

    booking_end = Property(name="bookings", type=booking, multiplicity=Multiplicity(0, "*"))
    room_end = Property(name="rooms", type=room, multiplicity=Multiplicity(0, "*"))
    booking_room = BinaryAssociation(name="booking_room", ends={booking_end, room_end})

    types = {booking, room}
    if with_association_class:
        agreed_price = Property(name="agreed_price", type=FloatType)
        additional_charges = Property(name="additional_charges", type=FloatType)
        types.add(
            AssociationClass(
                name="ReservedRoom",
                attributes={agreed_price, additional_charges},
                association=booking_room,
            )
        )

    domain_model = DomainModel(
        name="BookingModel",
        types=types,
        associations={booking_room},
    )

    table = Table(
        name="BookingTable",
        title="Bookings",
        action_buttons=True,
        data_binding=DataBinding(name="booking_binding", domain_concept=booking),
    )
    screen = Screen(
        name="Bookings",
        description="Booking screen",
        view_elements={table},
        is_main_page=True,
    )
    module = Module(name="BookingModule", screens={screen})
    gui_model = GUIModel(
        name="BookingApp",
        package="com.test.booking",
        versionCode="1",
        versionName="1.0",
        modules={module},
        description="Booking GUI",
    )
    return domain_model, gui_model


@pytest.fixture
def assoc_class_models():
    """Booking -- Room N:M THROUGH the ReservedRoom association class."""
    return _build_booking_models(with_association_class=True)


@pytest.fixture
def plain_nm_models():
    """Booking -- Room plain N:M (no association class)."""
    return _build_booking_models(with_association_class=False)


def _form_columns(generator):
    """Extract the formColumns metadata of the first table of the serialized GUI model."""
    payload = json.loads(generator._build_generation_context()["components_json"])

    def walk(nodes):
        for node in nodes:
            chart = node.get("chart") or {}
            if "formColumns" in chart:
                return chart["formColumns"]
            found = walk(node.get("children") or [])
            if found is not None:
                return found
        return None

    for page in payload.get("pages", []):
        found = walk(page.get("components", []))
        if found is not None:
            return found
    return []


def test_form_column_carries_association_class(assoc_class_models):
    """A list lookup backed by an association class exposes its attributes."""
    domain_model, gui_model = assoc_class_models
    association_class = next(
        cls for cls in domain_model.get_classes() if isinstance(cls, AssociationClass)
    )
    association_class.attributes = association_class.attributes | {
        Property(name="id", type=StringType),
    }
    generator = ReactGenerator(model=domain_model, gui_model=gui_model)

    form_columns = _form_columns(generator)
    rooms = next(col for col in form_columns if col["field"] == "rooms")

    assert rooms["column_type"] == "lookup"
    assert rooms["type"] == "list"
    assert rooms["target_type"] == "str"
    assert rooms["association_class"] == {
        "entity": "ReservedRoom",
        "fields": [
            {"name": "agreed_price", "type": "float", "required": True},
            {"name": "additional_charges", "type": "float", "required": True},
        ],
    }

    # Regular attribute columns are untouched
    assert all(
        "association_class" not in col for col in form_columns if col["field"] != "rooms"
    )

    # The standalone association-row form selects one entity per end, even
    # though the modeled relationship is many-to-many. Its payload must carry
    # both required endpoint IDs and must not ask for a server-owned link ID.
    for module in gui_model.modules:
        for screen in module.screens:
            for table in screen.view_elements:
                table.data_binding.domain_concept = association_class
    standalone_columns = _form_columns(generator)
    assert "id" not in {column["field"] for column in standalone_columns}
    endpoints = {column["field"]: column for column in standalone_columns
                 if column["column_type"] == "lookup"}
    assert set(endpoints) == {"bookings", "rooms"}
    assert endpoints["rooms"]["target_field"] == "number"
    assert endpoints["rooms"]["target_type"] == "str"
    assert endpoints["bookings"]["target_field"] == "id"
    assert endpoints["bookings"]["target_type"] == "int"
    assert all(column["required"] and column["type"] == "str"
               and "association_class" not in column for column in endpoints.values())


def test_form_column_without_association_class_unchanged(plain_nm_models):
    """A plain N:M lookup keeps exactly the metadata it had before."""
    domain_model, gui_model = plain_nm_models
    generator = ReactGenerator(model=domain_model, gui_model=gui_model)

    form_columns = _form_columns(generator)
    rooms = next(col for col in form_columns if col["field"] == "rooms")

    assert rooms == {
        "column_type": "lookup",
        "path": "rooms",
        "field": "rooms",
        "lookup_field": "number",
        "target_field": "number",
        "target_type": "str",
        "entity": "Room",
        "type": "list",
        "required": False,
    }
    assert all("association_class" not in col for col in form_columns)


def _booking_derived_models():
    """Booking model with a derived `totalPrice` and a plain `reference`
    attribute -- mirrors the real hotel-app model where totalPrice is
    computed server-side, not typed in by the client."""
    reference = Property(name="reference", type=StringType)
    total_price = Property(name="totalPrice", type=FloatType, is_derived=True)
    booking = Class(name="Booking", attributes={reference, total_price})

    domain_model = DomainModel(name="BookingDerivedModel", types={booking})

    table = Table(
        name="BookingTable",
        title="Bookings",
        columns=[FieldColumn(label="Total Price", field=total_price)],
        data_binding=DataBinding(name="booking_binding", domain_concept=booking),
    )
    screen = Screen(
        name="Bookings",
        description="Booking screen",
        view_elements={table},
        is_main_page=True,
    )
    module = Module(name="BookingModule", screens={screen})
    gui_model = GUIModel(
        name="BookingDerivedApp",
        package="com.test.booking",
        versionCode="1",
        versionName="1.0",
        modules={module},
        description="Booking GUI",
    )
    return domain_model, gui_model


def _table_columns(generator):
    """Extract the display `chart.columns` of the first table (the read path,
    as opposed to `chart.formColumns`, the create/edit-form write path)."""
    payload = json.loads(generator._build_generation_context()["components_json"])

    def walk(nodes):
        for node in nodes:
            chart = node.get("chart") or {}
            if "columns" in chart:
                return chart["columns"]
            found = walk(node.get("children") or [])
            if found is not None:
                return found
        return None

    for page in payload.get("pages", []):
        found = walk(page.get("components", []))
        if found is not None:
            return found
    return []


def test_form_columns_exclude_derived_attribute():
    """FAILS before the fix: totalPrice (is_derived=True) was included as a
    required editable create-form field -- the generated form literally asked
    the user to type in a value the system is supposed to compute."""
    domain_model, gui_model = _booking_derived_models()
    generator = ReactGenerator(model=domain_model, gui_model=gui_model)

    fields = {col["field"] for col in _form_columns(generator)}
    assert "reference" in fields
    assert "totalPrice" not in fields


def test_table_display_columns_keep_derived_attribute():
    """The read/display path (explicit table columns) must still show a
    derived attribute -- only the create/edit form excludes it."""
    domain_model, gui_model = _booking_derived_models()
    generator = ReactGenerator(model=domain_model, gui_model=gui_model)

    fields = {col["field"] for col in _table_columns(generator)}
    assert "totalPrice" in fields


def test_generated_page_embeds_association_class_metadata(assoc_class_models, tmp_path):
    """The generated page passes the association class metadata to the table."""
    domain_model, gui_model = assoc_class_models
    generator = ReactGenerator(
        model=domain_model, gui_model=gui_model, output_dir=str(tmp_path)
    )
    generator.generate()

    pages_dir = os.path.join(str(tmp_path), "src", "pages")
    page_content = ""
    for page_file in os.listdir(pages_dir):
        if page_file.endswith(".tsx"):
            with open(os.path.join(pages_dir, page_file), "r", encoding="utf-8") as f:
                page_content += f.read()

    assert "association_class" in page_content
    assert "ReservedRoom" in page_content
    assert "agreed_price" in page_content


def test_generated_table_component_renders_association_class_inputs(
    assoc_class_models, tmp_path
):
    """The generated table component reads, renders and submits association class attributes."""
    domain_model, gui_model = assoc_class_models
    generator = ReactGenerator(
        model=domain_model, gui_model=gui_model, output_dir=str(tmp_path)
    )
    generator.generate()

    component_path = os.path.join(
        str(tmp_path), "src", "components", "table", "TableComponent.tsx"
    )
    assert os.path.isfile(component_path), "TableComponent.tsx should be generated"
    with open(component_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Metadata key coming from the serializer and its normalized column property
    assert "association_class" in content
    assert "associationClass" in content
    # Per selected target inputs
    assert "setLinkAttrValue(col.field, String(targetId), linkField.name" in content
    # Edit prefill from the `<end>_links` payload
    assert "_links`]" in content
    # Submitted payload shape: [{ target: <id>, <association class attributes> }]
    assert "{ target: v }" in content
    assert ".map(v => coerceLookupTarget(col, v))" in content
    assert "targetType: col.column_type === \"lookup\"" in content


def test_table_component_is_model_independent(assoc_class_models, plain_nm_models, tmp_path):
    """The table component is data driven: models with and without an association
    class generate byte-identical component code, so plain N:M rendering is unchanged."""
    assoc_domain, assoc_gui = assoc_class_models
    plain_domain, plain_gui = plain_nm_models

    assoc_dir = os.path.join(str(tmp_path), "with_assoc")
    plain_dir = os.path.join(str(tmp_path), "without_assoc")
    ReactGenerator(model=assoc_domain, gui_model=assoc_gui, output_dir=assoc_dir).generate()
    ReactGenerator(model=plain_domain, gui_model=plain_gui, output_dir=plain_dir).generate()

    rel_path = os.path.join("src", "components", "table", "TableComponent.tsx")
    with open(os.path.join(assoc_dir, rel_path), "rb") as f:
        assoc_bytes = f.read()
    with open(os.path.join(plain_dir, rel_path), "rb") as f:
        plain_bytes = f.read()

    assert assoc_bytes == plain_bytes

    # ... and the plain model never emits the association class metadata
    plain_pages_dir = os.path.join(plain_dir, "src", "pages")
    for page_file in os.listdir(plain_pages_dir):
        if page_file.endswith(".tsx"):
            with open(os.path.join(plain_pages_dir, page_file), "r", encoding="utf-8") as f:
                assert "association_class" not in f.read()


# ---------------------------------------------------------------------------
# Row keys: how the generated table addresses one row in the REST API
# ---------------------------------------------------------------------------

def _row_key_fields_by_entity(generator):
    """Map each table binding's entity to its serialized row_key_fields."""
    payload = json.loads(generator._build_generation_context()["components_json"])
    found = {}

    def walk(node):
        if isinstance(node, dict):
            if "row_key_fields" in node and "entity" in node:
                found[node["entity"]] = node["row_key_fields"]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(payload)
    return found


def test_data_binding_row_key_fields(assoc_class_models, tmp_path):
    """A table addresses rows by the declared primary key, and an association
    class by both foreign keys in the backend's route order - never by
    guessing the first column of the row."""
    domain_model, _ = assoc_class_models
    classes = {cls.name: cls for cls in domain_model.get_classes()}
    tables = {
        Table(name="BookingTable", title="Bookings", action_buttons=True,
              data_binding=DataBinding(name="booking_binding", domain_concept=classes["Booking"])),
        Table(name="RoomTable", title="Rooms", action_buttons=True,
              data_binding=DataBinding(name="room_binding", domain_concept=classes["Room"])),
        Table(name="ReservedRoomTable", title="Links", action_buttons=True,
              data_binding=DataBinding(name="link_binding", domain_concept=classes["ReservedRoom"])),
    }
    screen = Screen(name="Admin", description="Admin screen", view_elements=tables, is_main_page=True)
    gui_model = GUIModel(
        name="BookingApp", package="com.test.booking", versionCode="1", versionName="1.0",
        modules={Module(name="AdminModule", screens={screen})}, description="Booking GUI",
    )
    generator = ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path))

    assert _row_key_fields_by_entity(generator) == {
        "Booking": ["id"],                          # surrogate key
        "Room": ["number"],                         # declared is_id attribute
        "ReservedRoom": ["bookings_id", "rooms_id"],  # /reservedroom/{bookings_id}/{rooms_id}/
    }
    generator.generate()
    component = (tmp_path / "src/components/table/TableComponent.tsx").read_text(encoding="utf-8")
    assert "selectedRowIndex" not in component
    assert "getRowKey(row, rowKeyFields)" in component
    assert "JSON.stringify(parts)" in component  # composite keys cannot alias on '/'
    assert "rowKey === selectedRowKey" in component
    assert "setSelectedRow(id, currentRow ?? null)" in component
    assert "aria-selected={isSelected}" in component


# ---------------------------------------------------------------------------
# Attribute defaults: preselected in the create form
# ---------------------------------------------------------------------------

def test_form_columns_carry_attribute_defaults_and_the_form_preselects_them(tmp_path):
    """An enumeration attribute with a model default (booking_status =
    pending_payment) must reach the form column as defaultValue, and the
    generated table must initialize a new record with it - an empty "" was
    posted before, which the backend rejects for an enumeration."""
    status = Enumeration(name="BookingStatus", literals={
        EnumerationLiteral(name="pending_payment"), EnumerationLiteral(name="confirmed"),
    })
    booking = Class(name="Booking", attributes={
        Property(name="reference", type=StringType),
        Property(name="booking_status", type=status, default_value="pending_payment"),
        Property(name="paid", type=BooleanType, default_value=False),
        Property(name="accepted", type=BooleanType),
    })
    domain_model = DomainModel(name="DefaultsModel", types={booking, status})
    table = Table(name="BookingTable", title="Bookings", action_buttons=True,
                  data_binding=DataBinding(name="booking_binding", domain_concept=booking))
    screen = Screen(name="Bookings", description="Bookings", view_elements={table}, is_main_page=True)
    gui_model = GUIModel(name="DefaultsApp", package="com.test.defaults", versionCode="1", versionName="1.0",
                         modules={Module(name="M", screens={screen})}, description="Defaults GUI")
    generator = ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path))

    columns = {col["field"]: col for col in _form_columns(generator)}
    assert columns["booking_status"]["type"] == "enum"
    assert columns["booking_status"]["defaultValue"] == "pending_payment"
    assert columns["paid"]["defaultValue"] is False

    generator.generate()
    with open(os.path.join(str(tmp_path), "src", "components", "table", "TableComponent.tsx"), encoding="utf-8") as f:
        component = f.read()
    assert "defaultValue: (col as any).defaultValue ?? (col as any).default_value" in component
    assert "Preselect the model's default" in component
    # Without a modeled default, unchecked booleans still initialize to false
    # before required-field validation, not the missing-text sentinel "".
    assert "An unchecked required checkbox is a valid false value" in component
    assert "String(col.defaultValue).toLowerCase() === 'true'" in component
    # An enum left unselected is omitted from the payload instead of sent as ""
    assert "col.type === 'enum' && (value === undefined || value === null || value === '')" in component


def test_lookup_options_identify_a_record_rather_than_describe_it():
    """A dropdown label has to tell two records apart. A business identifier wins,
    and an email beats a name: two guests called Jane look identical in a select."""
    from besser.generators.react.serialization import GuiSerializationMixin

    def prop(name, type_=StringType, **kwargs):
        return Property(name=name, type=type_, **kwargs)

    person = [prop("id", IntegerType, is_id=True), prop("name"), prop("email"), prop("phone_number")]
    assert GuiSerializationMixin._select_display_field(person) == "email"

    # An attribute the model marks as the business key outranks both.
    tagged = [prop("id", IntegerType, is_id=True), prop("name"), prop("email"),
              prop("passport", is_external_id=True)]
    assert GuiSerializationMixin._select_display_field(tagged) == "passport"

    # Without an email, a name is still the friendliest label available.
    room = [prop("number", IntegerType, is_id=True), prop("name"), prop("description")]
    assert GuiSerializationMixin._select_display_field(room) == "name"

    # With neither, fall back to the first non-id string attribute.
    plain = [prop("number", IntegerType, is_id=True), prop("description")]
    assert GuiSerializationMixin._select_display_field(plain) == "description"


def test_a_method_that_declines_is_not_reported_as_a_success():
    """A method that guards itself reports a refusal by returning false. Telling
    the user the operation completed successfully says the opposite of what
    happened, so the confirmation is withheld and the popup names the outcome."""
    component = os.path.join(
        os.path.dirname(besser.generators.react.__file__),
        "templates", "src", "components", "MethodButton.tsx.j2",
    )
    with open(component, encoding="utf-8") as f:
        code = f.read()

    assert "const wasDeclined = /^false$/i.test(String(formattedResult).trim());" in code
    # A result, a refusal included, is told by its dialog; the confirmation is for a method without one
    assert "if (!formattedResult) {" in code
    assert 'declined ? "Not applied" : [label || methodName, recordName]' in code


def test_generated_files_use_lf_line_endings(domain_model, gui_model, tmp_path):
    """git checks these templates out with CRLF on Windows (core.autocrlf), and
    a text-mode write translates "\n" to os.linesep - so a workspace generated
    on a Windows host shipped CRLF that no LF quote from the agent can match."""
    ReactGenerator(
        model=domain_model, gui_model=gui_model, output_dir=str(tmp_path)
    ).generate()

    offenders = []
    for root, _, names in os.walk(str(tmp_path)):
        for name in names:
            full = os.path.join(root, name)
            with open(full, "rb") as f:
                raw = f.read()
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                continue            # binary asset (images)
            if b"\r" in raw:
                offenders.append(os.path.relpath(full, str(tmp_path)))

    assert offenders == [], offenders


def test_index_html_loads_no_external_fonts_without_personalization(domain_model, gui_model, tmp_path):
    ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app')).generate()
    index = (tmp_path / 'app' / 'index.html').read_text(encoding='utf-8')
    assert 'fonts.googleapis.com' not in index
    assert 'cdn.jsdelivr.net' not in index


def test_index_html_loads_only_the_personalized_fonts_it_uses(domain_model, gui_model, tmp_path):
    gui_model.stylesheet = 'body { font-family: OpenDyslexic, "Comic Sans MS", Verdana, sans-serif !important; }'
    ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app')).generate()
    index = (tmp_path / 'app' / 'index.html').read_text(encoding='utf-8')
    assert 'https://cdn.jsdelivr.net/npm/@fontsource/opendyslexic@5.3.0/index.css' in index
    assert 'fonts.googleapis.com' not in index


def test_read_aloud_audio_is_off_unless_the_caller_asks(domain_model, gui_model, tmp_path):
    # Callers that carry no user key (GitHub deploy, Spec-Driven runs) must not spend the server's.
    from besser.generators.web_app import WebAppGenerator
    _read_aloud_text(gui_model)
    with patch('besser.generators.gui.tts.create_text2speech') as create:
        ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app')).generate()
    create.assert_not_called()
    assert WebAppGenerator(domain_model, gui_model, output_dir=str(tmp_path / 'web')).read_aloud_audio is False


def _wav_provider():
    from besser.generators.gui.tts.base import SpeechAudio
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(24000)
        stream.writeframes(b'\x00\x00' * 100)
    return SimpleNamespace(configuration={'provider': 'fake'},
                           text2speech=MagicMock(return_value=SpeechAudio(audio.getvalue())))


def _read_aloud_screen(name, content):
    text = Text(name=f'{name}_text', content=content)
    text.custom_attributes = {'data-besser-read-aloud': 'true'}
    return Screen(name=name, description='', view_elements={text})


def test_read_aloud_cap_covers_all_pages_of_one_request(domain_model, gui_model, tmp_path):
    # Each page is under the cap; together they are over it.
    from besser.generators.gui.gui_audio import MAX_AUDIO_CHARS, ReadAloudAudioError
    words = 'word ' * (MAX_AUDIO_CHARS // 5 * 6 // 10)
    module = next(iter(gui_model.modules))
    module.screens = {_read_aloud_screen('First', words), _read_aloud_screen('Second', words)}
    with patch('besser.generators.gui.tts.create_text2speech', return_value=_wav_provider()):
        with pytest.raises(ReadAloudAudioError, match='too much read-aloud text'):
            ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app'),
                           read_aloud_audio=True).generate()


def test_read_aloud_cap_is_shared_by_the_versions_of_one_request(domain_model, gui_model, tmp_path):
    from besser.generators.gui.gui_audio import MAX_AUDIO_CHARS, ReadAloudAudioError, ReadAloudBudget
    _read_aloud_text(gui_model, 'word ' * (MAX_AUDIO_CHARS // 5 * 6 // 10))
    budget = ReadAloudBudget()
    with patch('besser.generators.gui.tts.create_text2speech', return_value=_wav_provider()):
        ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'v1'),
                       read_aloud_audio=True, read_aloud_budget=budget).generate()
        with pytest.raises(ReadAloudAudioError, match='too much read-aloud text'):
            ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'v2'),
                           read_aloud_audio=True, read_aloud_budget=budget).generate()


def test_read_aloud_summary_keeps_its_heading_on_its_own_line(domain_model, gui_model, tmp_path):
    # A summary's content is "heading\ntext", shown with white-space: pre-line.
    text = _read_aloud_text(gui_model, 'Summary\nKeep your details ready.')
    text.custom_attributes = {'data-besser-read-aloud': 'true', 'data-besser-gui-summary': 'true'}
    with patch('besser.generators.gui.tts.create_text2speech', return_value=_wav_provider()):
        ReactGenerator(model=domain_model, gui_model=gui_model, output_dir=str(tmp_path / 'app'),
                       read_aloud_audio=True).generate()
    page = next((tmp_path / 'app' / 'src' / 'pages').glob('*.tsx')).read_text(encoding='utf-8')
    assert '<ReadAloud' in page
    assert json.dumps('Summary\nKeep your details ready.') in page
