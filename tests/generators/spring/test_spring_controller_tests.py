"""JUnit 5 + MockMvc tests generated into the Spring project (#898): one CRUD round trip per controller."""

from pathlib import Path

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, FloatType, Generalization,
    IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.spring import SpringBackendGenerator

TEST_DIR = Path("src", "test", "java", "com", "example", "controller")


def generate(model: DomainModel, tmp_path) -> Path:
    project = tmp_path / "project"
    SpringBackendGenerator(model, output_dir=str(project)).generate()
    return project


def read_test(project: Path, class_name: str) -> str:
    return (project / TEST_DIR / f"{class_name}ControllerTests.java").read_text(encoding="utf-8")


def test_a_controller_gets_a_crud_round_trip(tmp_path):
    note = Class("Note", {Property("id", IntegerType, is_id=True), Property("text", StringType),
                          Property("pinned", BooleanType, is_optional=True)})
    java = read_test(generate(DomainModel("Notes", types={note}), tmp_path), "Note")

    assert java == '''package com.example.controller;

import com.example.entity.Note;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@SpringBootTest
@AutoConfigureMockMvc
class NoteControllerTests {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    private Note sample() {
        Note entity = new Note();
        entity.setPinned(true);
        entity.setText("sample");
        return entity;
    }

    private Note read(String json) throws Exception {
        return objectMapper.readValue(json, Note.class);
    }

    @Test
    void createReadUpdateDelete() throws Exception {
        String created = mockMvc.perform(post("/api/note")
                .contentType(MediaType.APPLICATION_JSON)
                .content(objectMapper.writeValueAsString(sample())))
            .andExpect(status().isOk())
            .andReturn().getResponse().getContentAsString();
        Integer id = read(created).getId();
        assertNotNull(id);

        mockMvc.perform(get("/api/note/{id}", id))
            .andExpect(status().isOk());

        Note changed = sample();
        changed.setText("updated");
        mockMvc.perform(put("/api/note/{id}", id)
                .contentType(MediaType.APPLICATION_JSON)
                .content(objectMapper.writeValueAsString(changed)))
            .andExpect(status().isOk());
        String stored = mockMvc.perform(get("/api/note/{id}", id))
            .andExpect(status().isOk())
            .andReturn().getResponse().getContentAsString();
        assertEquals("updated", read(stored).getText());

        mockMvc.perform(delete("/api/note/{id}", id))
            .andExpect(status().isNoContent());
        mockMvc.perform(get("/api/note/{id}", id))
            .andExpect(status().isNotFound());
    }

}'''  # the templates end without a newline, like every other file of the project


def test_sample_covers_inherited_natural_id_enum_and_time_types(tmp_path):
    genre = Enumeration("Genre", {EnumerationLiteral("NOVEL"), EnumerationLiteral("ESSAY")})
    item = Class("Item", is_abstract=True)
    item.attributes = {Property("code", StringType, is_id=True), Property("price", FloatType)}
    book = Class("Book", {Property("genre", genre), Property("released", DateType),
                          Property("tags", StringType, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel("Shop", types={genre, item, book},
                        generalizations={Generalization(general=item, specific=book)})
    java = read_test(generate(model, tmp_path), "Book")

    assert (
        "        Book entity = new Book();\n"
        '        entity.setCode("sample");\n'
        "        entity.setGenre(Genre.ESSAY);\n"
        "        entity.setPrice(1.5f);\n"
        "        entity.setReleased(LocalDate.of(2024, 1, 15));\n"
        "        return entity;\n"
    ) in java
    assert "import com.example.entity.Genre;\n" in java
    assert "import java.time.LocalDate;\n" in java
    # A natural key is sent by the client, so the id read back is the one it sent.
    assert "        String id = read(created).getCode();\n" in java
    # No String attribute other than the key: the update round trip checks the status only.
    assert "changed.set" not in java and "assertEquals" not in java


def test_abstract_classes_get_no_controller_test(tmp_path):
    item = Class("Item", {Property("id", IntegerType, is_id=True)}, is_abstract=True)
    book = Class("Book", {Property("title", StringType)})
    model = DomainModel("Shop", types={item, book}, generalizations={Generalization(general=item, specific=book)})
    project = generate(model, tmp_path)

    assert sorted(path.name for path in (project / TEST_DIR).iterdir()) == ["BookControllerTests.java"]
