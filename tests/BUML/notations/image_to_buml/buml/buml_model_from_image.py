####################
# STRUCTURAL MODEL #
####################

from besser.BUML.metamodel.structural import (
    Class, Property, Method, Parameter,
    BinaryAssociation, Generalization, DomainModel,
    Enumeration, EnumerationLiteral, Multiplicity,
    StringType, IntegerType, FloatType, BooleanType,
    TimeType, DateType, DateTimeType, TimeDeltaType,
    AnyType, Constraint, AssociationClass, Metadata, MethodImplementationType
)
import datetime

# Classes
Library = Class(name="Library")
Author = Class(name="Author")
Book = Class(name="Book")

# Library class attributes and methods
Library_name: Property = Property(name="name", type=StringType)
Library_address: Property = Property(name="address", type=StringType)
Library.attributes={Library_address, Library_name}

# Author class attributes and methods
Author_name: Property = Property(name="name", type=StringType)
Author_email: Property = Property(name="email", type=StringType)
Author.attributes={Author_email, Author_name}

# Book class attributes and methods
Book_title: Property = Property(name="title", type=StringType)
Book_pages: Property = Property(name="pages", type=IntegerType)
Book_release: Property = Property(name="release", type=DateType)
Book.attributes={Book_pages, Book_release, Book_title}

# Relationships
has: BinaryAssociation = BinaryAssociation(
    name="has",
    ends={
        Property(name="Library", type=Library, multiplicity=Multiplicity(1, 1)),
        Property(name="Book", type=Book, multiplicity=Multiplicity(0, 9999))
    }
)
writtenBy: BinaryAssociation = BinaryAssociation(
    name="writtenBy",
    ends={
        Property(name="Book", type=Book, multiplicity=Multiplicity(0, 9999)),
        Property(name="Author", type=Author, multiplicity=Multiplicity(1, 9999))
    }
)

# Domain Model
domain_model = DomainModel(
    name="DomainModel",
    types={Library, Author, Book},
    associations={has, writtenBy},
    generalizations=set(),
    metadata=None
)
