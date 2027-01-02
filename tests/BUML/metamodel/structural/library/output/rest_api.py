import os, json
from fastapi import FastAPI, HTTPException
from pydantic import ValidationError
from pydantic_classes import *

app = FastAPI()

############################################
#
# Lists to store the data (json)
#
############################################

library_list = []
book_list = []
author_list = []


############################################
#
#   Library functions
#
############################################

@app.get("/library/", response_model=List[Library], tags=["library"])
def get_all_library():
    return library_list

@app.get("/library/{id}/", response_model=Library, tags=["library"])
def get_library(id : int):
    for library in library_list:
        if library.id == id:
            return library
    raise HTTPException(status_code=404, detail="Library not found")

@app.post("/library/", response_model=Library, tags=["library"])
def create_library(library: Library):
    for existing_library in library_list:
        if existing_library.id == library.id:
            raise HTTPException(status_code=400, detail=f"Library with id {existing_library.id} already exists")


    library_list.append(library)
    return library




@app.put("/library/{id}/", response_model=Library, tags=["library"])
def change_library(id : int, updated_library: Library):
    for index, library in enumerate(library_list): 
        if library.id == id:
            library_list[index] = updated_library
            return updated_library
    raise HTTPException(status_code=404, detail="Library not found")

@app.patch("/library/{id}/{attribute_to_change}", response_model=Library, tags=["library"])
def update_library(id : int,  attribute_to_change: str, updated_data: str):
    for index, library in enumerate(library_list):
        if library.id == id:
            library_values = library.model_dump(by_alias=True)
            if attribute_to_change not in library_values:
                raise HTTPException(status_code=400, detail=f"Attribute '{attribute_to_change}' does not exist")
            library_values[attribute_to_change] = updated_data
            try:
                updated_library = Library.model_validate(library_values)
            except ValidationError as error:
                raise HTTPException(status_code=422, detail=error.errors(include_url=False, include_context=False, include_input=False))
            library_list[index] = updated_library
            return updated_library
    raise HTTPException(status_code=404, detail="Library not found")

@app.delete("/library/{id}/", tags=["library"])
def delete_library(id : int):
    for index, library in enumerate(library_list):
        if library.id == id:
            library_list.pop(index)
            return {"message": "Item deleted successfully"}
    raise HTTPException(status_code=404, detail="Library not found") 

############################################
#
#   Book functions
#
############################################

@app.get("/book/", response_model=List[Book], tags=["book"])
def get_all_book():
    return book_list

@app.get("/book/{id}/", response_model=Book, tags=["book"])
def get_book(id : int):
    for book in book_list:
        if book.id == id:
            return book
    raise HTTPException(status_code=404, detail="Book not found")

@app.post("/book/", response_model=Book, tags=["book"])
def create_book(book: Book):
    for existing_book in book_list:
        if existing_book.id == book.id:
            raise HTTPException(status_code=400, detail=f"Book with id {existing_book.id} already exists")

    if book.locatedIn is not None:
        if not any(existing_library.id == book.locatedIn.id for existing_library in library_list):
            raise HTTPException(status_code=400, detail="Library not found")
    if book.writtenBy is not None:
        for related_id in book.writtenBy:
            if not any(existing_author.id == related_id for existing_author in author_list):
                raise HTTPException(status_code=404, detail=f"Author with ID {related_id} not found")

    book_list.append(book)
    return book




@app.put("/book/{id}/", response_model=Book, tags=["book"])
def change_book(id : int, updated_book: Book):
    if updated_book.locatedIn is not None:
        if not any(existing_library.id == updated_book.locatedIn.id for existing_library in library_list):
            raise HTTPException(status_code=400, detail="Library not found")
    if updated_book.writtenBy is not None:
        for related_id in updated_book.writtenBy:
            if not any(existing_author.id == related_id for existing_author in author_list):
                raise HTTPException(status_code=404, detail=f"Author with ID {related_id} not found")
    for index, book in enumerate(book_list): 
        if book.id == id:
            book_list[index] = updated_book
            return updated_book
    raise HTTPException(status_code=404, detail="Book not found")

@app.patch("/book/{id}/{attribute_to_change}", response_model=Book, tags=["book"])
def update_book(id : int,  attribute_to_change: str, updated_data: str):
    for index, book in enumerate(book_list):
        if book.id == id:
            book_values = book.model_dump(by_alias=True)
            if attribute_to_change not in book_values:
                raise HTTPException(status_code=400, detail=f"Attribute '{attribute_to_change}' does not exist")
            book_values[attribute_to_change] = updated_data
            try:
                updated_book = Book.model_validate(book_values)
            except ValidationError as error:
                raise HTTPException(status_code=422, detail=error.errors(include_url=False, include_context=False, include_input=False))
            book_list[index] = updated_book
            return updated_book
    raise HTTPException(status_code=404, detail="Book not found")

@app.delete("/book/{id}/", tags=["book"])
def delete_book(id : int):
    for index, book in enumerate(book_list):
        if book.id == id:
            book_list.pop(index)
            return {"message": "Item deleted successfully"}
    raise HTTPException(status_code=404, detail="Book not found") 

############################################
#
#   Author functions
#
############################################

@app.get("/author/", response_model=List[Author], tags=["author"])
def get_all_author():
    return author_list

@app.get("/author/{id}/", response_model=Author, tags=["author"])
def get_author(id : int):
    for author in author_list:
        if author.id == id:
            return author
    raise HTTPException(status_code=404, detail="Author not found")

@app.post("/author/", response_model=Author, tags=["author"])
def create_author(author: Author):
    for existing_author in author_list:
        if existing_author.id == author.id:
            raise HTTPException(status_code=400, detail=f"Author with id {existing_author.id} already exists")

    if author.publishes is not None:
        for related_id in author.publishes:
            if not any(existing_book.id == related_id for existing_book in book_list):
                raise HTTPException(status_code=404, detail=f"Book with ID {related_id} not found")

    author_list.append(author)
    return author




@app.put("/author/{id}/", response_model=Author, tags=["author"])
def change_author(id : int, updated_author: Author):
    if updated_author.publishes is not None:
        for related_id in updated_author.publishes:
            if not any(existing_book.id == related_id for existing_book in book_list):
                raise HTTPException(status_code=404, detail=f"Book with ID {related_id} not found")
    for index, author in enumerate(author_list): 
        if author.id == id:
            author_list[index] = updated_author
            return updated_author
    raise HTTPException(status_code=404, detail="Author not found")

@app.patch("/author/{id}/{attribute_to_change}", response_model=Author, tags=["author"])
def update_author(id : int,  attribute_to_change: str, updated_data: str):
    for index, author in enumerate(author_list):
        if author.id == id:
            author_values = author.model_dump(by_alias=True)
            if attribute_to_change not in author_values:
                raise HTTPException(status_code=400, detail=f"Attribute '{attribute_to_change}' does not exist")
            author_values[attribute_to_change] = updated_data
            try:
                updated_author = Author.model_validate(author_values)
            except ValidationError as error:
                raise HTTPException(status_code=422, detail=error.errors(include_url=False, include_context=False, include_input=False))
            author_list[index] = updated_author
            return updated_author
    raise HTTPException(status_code=404, detail="Author not found")

@app.delete("/author/{id}/", tags=["author"])
def delete_author(id : int):
    for index, author in enumerate(author_list):
        if author.id == id:
            author_list.pop(index)
            return {"message": "Item deleted successfully"}
    raise HTTPException(status_code=404, detail="Author not found") 



############################################
# Maintaining the server
############################################
if __name__ == "__main__":
    import uvicorn
    openapi_schema = app.openapi()
    output_dir = os.path.join(os.getcwd(), 'output')
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'openapi_specs.json')
    print(f"Writing OpenAPI schema to {output_file}")
    with open(output_file, 'w') as file:
        json.dump(openapi_schema, file)
    uvicorn.run(app, host="127.0.0.1", port=8000)



