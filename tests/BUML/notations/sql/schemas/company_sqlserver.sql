USE [Company]
GO
/****** Object:  Table [dbo].[Employees] ******/
SET ANSI_NULLS ON
GO
SET QUOTED_IDENTIFIER ON
GO
CREATE TABLE [dbo].[Employees](
	[EmployeeID] [int] IDENTITY(1,1) NOT NULL,
	[LastName] [nvarchar](20) NOT NULL,
	[First Name] [nvarchar](10) NOT NULL,
	[BirthDate] [datetime] NULL,
	[Salary] [money] NULL,
	[Photo] [varbinary](max) NULL,
	[ReportsTo] [int] NULL,
	[RowGuid] [uniqueidentifier] NOT NULL,
 CONSTRAINT [PK_Employees] PRIMARY KEY CLUSTERED 
(
	[EmployeeID] ASC
)WITH (PAD_INDEX = OFF, STATISTICS_NORECOMPUTE = OFF, IGNORE_DUP_KEY = OFF) ON [PRIMARY]
) ON [PRIMARY] TEXTIMAGE_ON [PRIMARY]
GO
CREATE TABLE [dbo].[Orders](
	[OrderID] [int] IDENTITY(1,1) NOT NULL,
	[EmployeeID] [int] NOT NULL,
	[OrderDate] [date] NOT NULL,
	[Freight] [decimal](18, 2) NULL,
	[Paid] [bit] NOT NULL,
	[Priority] [varchar](6) NOT NULL,
 CONSTRAINT [PK_Orders] PRIMARY KEY CLUSTERED ([OrderID] ASC)
)
GO
CREATE TABLE [dbo].[Order Details](
	[OrderID] [int] NOT NULL,
	[LineNo] [smallint] NOT NULL,
	[Description] [nvarchar](max) NULL,
	[Unit Price] [money] NOT NULL,
	[Total]  AS ([Unit Price]*(2)),
 CONSTRAINT [PK_Order_Details] PRIMARY KEY CLUSTERED ([OrderID] ASC, [LineNo] ASC)
)
GO
CREATE PROCEDURE [dbo].[CleanUp] AS
BEGIN
  CREATE TABLE #Temp (ID int);
  DELETE FROM [dbo].[Orders];
END
GO
ALTER TABLE [dbo].[Employees] ADD  CONSTRAINT [DF_Employees_RowGuid]  DEFAULT (newid()) FOR [RowGuid]
GO
ALTER TABLE [dbo].[Orders] ADD  CONSTRAINT [DF_Orders_Paid]  DEFAULT ((0)) FOR [Paid]
GO
ALTER TABLE [dbo].[Employees]  WITH NOCHECK ADD  CONSTRAINT [FK_Employees_Employees] FOREIGN KEY([ReportsTo])
REFERENCES [dbo].[Employees] ([EmployeeID])
GO
ALTER TABLE [dbo].[Employees] CHECK CONSTRAINT [FK_Employees_Employees]
GO
ALTER TABLE [dbo].[Orders]  WITH CHECK ADD  CONSTRAINT [FK_Orders_Employees] FOREIGN KEY([EmployeeID])
REFERENCES [dbo].[Employees] ([EmployeeID])
GO
ALTER TABLE [dbo].[Order Details]  WITH CHECK ADD  CONSTRAINT [FK_Details_Orders] FOREIGN KEY([OrderID])
REFERENCES [dbo].[Orders] ([OrderID])
ON DELETE CASCADE
GO
ALTER TABLE [dbo].[Orders]  WITH CHECK ADD  CONSTRAINT [CK_Priority] CHECK  (([Priority]='high' OR [Priority]='normal' OR [Priority]='low'))
GO
