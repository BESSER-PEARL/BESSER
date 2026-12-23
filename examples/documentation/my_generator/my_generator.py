import os

from besser.BUML.metamodel.structural import DomainModel
from besser.generators import GeneratorInterface
from besser.utilities.generation_trace import traced_environment


class MyGenerator(GeneratorInterface):
    def __init__(self, model: DomainModel, output_dir: str = None):
        super().__init__(model, output_dir)

    def generate(self):
        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        template = traced_environment(templates_path).get_template("my_template.py.j2")
        # 1. Traverse the model
        for cls in self.model.classes_sorted_by_inheritance():
            # 2. Render a template
            rendered = template.render(cls=cls)
            # 3. Write the file to the output directory
            self._write_traced(f"{cls.name}.py", rendered)
