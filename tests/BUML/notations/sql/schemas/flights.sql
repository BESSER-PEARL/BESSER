create table airport (
  iata char(3) primary key,
  city varchar(60) not null,
  latitude decimal(8,5),
  opened interval
);
create table aircraft (
  registration varchar(10) not null primary key,
  seats int not null check (seats > 0 and seats <= 900),
  status varchar(20) not null default 'active' check (status in ('active', 'in repair', 'retired'))
);
create table flight (
  flight_no varchar(8) not null,
  departs_on date not null,
  origin char(3) not null references airport (iata),
  destination char(3) not null references airport (iata),
  diverted_to char(3) references airport (iata),
  aircraft_registration varchar(10) references aircraft,
  primary key (flight_no, departs_on),
  check (origin <> destination)
);
create table booking (
  reference char(6) primary key,
  flight_no varchar(8) not null,
  departs_on date not null,
  passenger varchar(100) not null,
  seat varchar(4),
  foreign key (flight_no, departs_on) references flight (flight_no, departs_on),
  unique (flight_no, departs_on, seat)
);
