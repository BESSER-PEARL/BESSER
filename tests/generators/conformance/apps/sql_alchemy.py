import enum

from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import UnmappedInstanceError

from besser.generators.sql_alchemy import SQLAlchemyGenerator
from tests.generators.conformance.app import NotMeaningful, Refused
from tests.generators.conformance.apps.python_classes import ObjectsApp, load
from tests.generators.conformance.records import check_column


class SQLAlchemyApp(ObjectsApp):
    module_name = "generated_sql_alchemy"

    def start(self):
        SQLAlchemyGenerator(self.model, output_dir=str(self.folder), ocl_check_constraints=True).generate()
        self.module = load(self.folder / "sql_alchemy.py", self.module_name)
        self.engine = create_engine("sqlite://")
        self.module._configure_sqlite_engine(self.engine)
        self.module.Base.metadata.create_all(self.engine)
        self.session = Session(self.engine)

    def stop(self):
        self.session.close()
        self.engine.dispose()
        self.module.engine.dispose()
        super().stop()

    def _checked(self, record, values):
        """Refuse what the declared type of a column excludes."""
        columns = inspect(type(record)).columns
        for name, value in values.items():
            if name in columns and not isinstance(value, (list, enum.Enum)):
                check_column(columns[name].type.compile(self.engine.dialect), value)

    def make(self, cls, **values):
        values = self.given(cls, values)
        try:
            record = getattr(self.module, cls)(**values)
            self._checked(record, values)
            self.session.add(record)
            self.session.commit()
        except (SQLAlchemyError, UnmappedInstanceError, TypeError) as error:
            self.session.rollback()
            raise Refused(str(error)) from None
        return record

    def change(self, record, **values):
        for name, value in values.items():
            setattr(record, name, value)
        self.session.commit()

    def get(self, record, name):
        self.session.expire_all()
        return super().get(record, name)

    def delete(self, record):
        self.session.delete(record)
        try:
            self.session.commit()
        except SQLAlchemyError as error:
            self.session.rollback()
            raise Refused(str(error)) from None

    def exists(self, record):
        return inspect(record).persistent

    def all(self, cls):
        return self.session.query(getattr(self.module, cls)).all()

    def refuses_a_twin(self, cls, **values):
        return self.refuses(cls, **values)

    def shows_publicly(self, record, name):
        raise NotMeaningful  # a mapped class is not what a client sees
