impl<E:Default,S:AsRef<Path>> LoadSheet<S> for IOResult<Tens<E>> where Tens<E>:for<'a> ReadSheet<&'a Spreadsheet>{
	fn load_sheet(sheetpath:S)->Self{
		let mut result=Ok(Default::default());

		result.read_sheet(&mut [0,0,0],sheetpath.as_ref());
		result
	}
}
impl<E:Default,S:AsRef<Path>> LoadSheet<S> for Tens<E> where Tens<E>:for<'a> ReadSheet<&'a Path>{
	fn load_sheet(sheetpath:S)->Self{Self::from_sheet(sheetpath.as_ref())}
}
impl<E:Default> From<Spreadsheet> for Tens<E> where Tens<E>:ReadSheet<Spreadsheet>{
	fn from(sheet:Spreadsheet)->Tens<E>{Self::from_sheet(sheet)}
}
impl<E:Default> From<Worksheet> for Tens<E> where Tens<E>:ReadSheet<Worksheet>{
	fn from(sheet:Worksheet)->Tens<E>{Self::from_sheet(sheet)}
}
impl<E:Default> ReadSheet<&Path> for IOResult<Tens<E>> where Tens<E>:for<'a> ReadSheet<&'a Spreadsheet>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Path){
		let x=match xlsx::read(sheet){Err(e)=>return *self=Err(IOError::new(IOErrorKind::Other,e)),Ok(x)=>x};
		if let Ok(t)=self{return t.read_sheet(indices,&x)}

		let mut t:Tens<E>=Default::default();
		t.read_sheet(indices,&x);

		*self=Ok(t)
	}
}
impl<E:Default> ReadSheet<&Path> for Tens<E> where Tens<E>:for<'a> ReadSheet<&'a Spreadsheet>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Path){
		if self.dims().len()==0&&self.buffer_len()==0{
			self.layout_mut().push_axis(0,1);
		}
		let x=xlsx::read(sheet).unwrap();
		self.read_sheet(indices,&x);
	}
}
impl<E:Default> ReadSheet<&Spreadsheet> for Tens<E> where Tens<E>:for<'a> ReadSheet<&'a Worksheet>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Spreadsheet){
		if self.dims().len()==0&&self.buffer_len()==0{
			self.layout_mut().push_axis(0,1);
		}
		assert!(indices.len()>=3);
		let im3=indices.len()-3;

		for n in 0..{
			indices[im3]=n as isize;
			self.read_sheet(indices,if let Some(s)=sheet.get_sheet(&n){s}else{break});
		}
	}
}
impl<E:Default> ReadSheet<Spreadsheet> for Tens<E> where Tens<E>:for<'a> ReadSheet<&'a Spreadsheet>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:Spreadsheet){self.read_sheet(indices,&sheet)}
}
impl<E:Default> ReadSheet<Worksheet> for Tens<E> where Tens<E>:for<'a> ReadSheet<&'a Worksheet>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:Worksheet){self.read_sheet(indices,&sheet)}
}
impl ReadSheet<&Worksheet> for Tens<Option<Cell>>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Worksheet){
		if self.dims().len()==0&&self.buffer_len()==0{
			self.layout_mut().push_axis(0,1);
		}
		assert!(indices.len()>=2);

		let (xstop,ystop)=sheet.get_highest_column_and_row();
		let im2=indices.len()-2;

		while indices.len()>self.rank(){
			self.unsqueeze_dim(0);
		}

		self.pad_dim_to(-2,xstop as usize,None);
		self.pad_dim_to(-1,ystop as usize,None);
		if im2>0{
			self.pad_dim_to(-3,(indices[im2-1]+1) as usize,None);
		}

		for x in 0..xstop{
			indices[im2]=x as isize;
			for y in 0..ystop{
				indices[im2+1]=y as isize;
				self[&indices[..]]=sheet.get_cell((x+1,y+1)).cloned();
			}
		}
	}
}
impl ReadSheet<&Worksheet> for Tens<String>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Worksheet){
		if self.dims().len()==0&&self.buffer_len()==0{
			self.layout_mut().push_axis(0,1);
		}
		assert!(indices.len()>=2);

		let (xstop,ystop)=sheet.get_highest_column_and_row();
		let im2=indices.len()-2;

		while indices.len()>self.rank(){
			self.unsqueeze_dim(0);
		}

		self.pad_dim_to(-2,xstop as usize,String::new());
		self.pad_dim_to(-1,ystop as usize,String::new());
		if im2>0{
			self.pad_dim_to(-3,(indices[im2-1]+1) as usize,String::new());
		}

		for x in 0..xstop{
			indices[im2]=x as isize;
			for y in 0..ystop{
				indices[im2+1]=y as isize;
				self[&indices[..]]=sheet.get_value((x+1,y+1));
			}
		}
	}
}
impl ReadSheet<&Worksheet> for Tens<f32>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Worksheet){
		if self.dims().len()==0&&self.buffer_len()==0{
			self.layout_mut().push_axis(0,1);
		}
		assert!(indices.len()>=2);

		let (xstop,ystop)=sheet.get_highest_column_and_row();
		let im2=indices.len()-2;

		while indices.len()>self.rank(){
			self.unsqueeze_dim(0);
		}
		assert!(self.rank()>1);

		self.pad_dim_to(-2,xstop as usize,f32::NAN);
		self.pad_dim_to(-1,ystop as usize,f32::NAN);
		if im2>0{
			self.pad_dim_to(-3,(indices[im2-1]+1) as usize,f32::NAN);
		}

		for x in 0..xstop{
			indices[im2]=x as isize;
			for y in 0..ystop{
				indices[im2+1]=y as isize;
				self[&indices[..]]=sheet.get_value_number((x+1,y+1)).unwrap_or(f64::NAN) as f32;
			}
		}
	}
}
impl ReadSheet<&Worksheet> for Tens<f64>{
	fn read_sheet(&mut self,indices:&mut [isize],sheet:&Worksheet){
		if self.dims().len()==0&&self.buffer_len()==0{
			self.layout_mut().push_axis(0,1);
		}
		assert!(indices.len()>=2);

		let (xstop,ystop)=sheet.get_highest_column_and_row();
		let im2=indices.len()-2;

		while indices.len()>self.rank(){
			self.unsqueeze_dim(0);
		}

		self.pad_dim_to(-2,xstop as usize,f64::NAN);
		self.pad_dim_to(-1,ystop as usize,f64::NAN);
		if im2>0{self.pad_dim_to(-3,(indices[im2-1]+1) as usize,f64::NAN)}

		for x in 0..xstop{
			indices[im2]=x as isize;
			for y in 0..ystop{
				indices[im2+1]=y as isize;
				self[&indices[..]]=sheet.get_value_number((x+1,y+1)).unwrap_or(f64::NAN);
			}
		}
	}
}
impl WriteSheet<Spreadsheet> for Tens<String>{
	fn write_sheet(&self,sheet:&mut Spreadsheet){
		let t=sheeted(self);
		for n in 0..t.dims()[0]{
			let grid=t.slice_dim(0,n..n+1).squeeze_dim(0);
			write_grid(worksheet_at(sheet,n),&grid,|ws,x,y,e|{ws.get_cell_mut((x,y)).set_value(e.clone());});
		}
	}
}
impl WriteSheet<Spreadsheet> for Tens<f32>{
	fn write_sheet(&self,sheet:&mut Spreadsheet){
		let t=sheeted(self);
		for n in 0..t.dims()[0]{
			let grid=t.slice_dim(0,n..n+1).squeeze_dim(0);
									// NaN cells are left empty, which read back as NaN
			write_grid(worksheet_at(sheet,n),&grid,|ws,x,y,e|if !e.is_nan(){ws.get_cell_mut((x,y)).set_value_number(*e);});
		}
	}
}
impl WriteSheet<Spreadsheet> for Tens<f64>{
	fn write_sheet(&self,sheet:&mut Spreadsheet){
		let t=sheeted(self);
		for n in 0..t.dims()[0]{
			let grid=t.slice_dim(0,n..n+1).squeeze_dim(0);
									// NaN cells are left empty, which read back as NaN
			write_grid(worksheet_at(sheet,n),&grid,|ws,x,y,e|if !e.is_nan(){ws.get_cell_mut((x,y)).set_value_number(*e);});
		}
	}
}
impl WriteSheet<Worksheet> for Tens<String>{
	fn write_sheet(&self,ws:&mut Worksheet){
		assert_eq!(self.rank(),2,"cannot write a rank {} tensor to a single worksheet. expected rank 2 [columns,rows]",self.rank());
		write_grid(ws,self.as_view(),|ws,x,y,e|{ws.get_cell_mut((x,y)).set_value(e.clone());});
	}
}
impl WriteSheet<Worksheet> for Tens<f32>{
	fn write_sheet(&self,ws:&mut Worksheet){
		assert_eq!(self.rank(),2,"cannot write a rank {} tensor to a single worksheet. expected rank 2 [columns,rows]",self.rank());
									// NaN cells are left empty, which read back as NaN
		write_grid(ws,self.as_view(),|ws,x,y,e|if !e.is_nan(){ws.get_cell_mut((x,y)).set_value_number(*e);});
	}
}
impl WriteSheet<Worksheet> for Tens<f64>{
	fn write_sheet(&self,ws:&mut Worksheet){
		assert_eq!(self.rank(),2,"cannot write a rank {} tensor to a single worksheet. expected rank 2 [columns,rows]",self.rank());
									// NaN cells are left empty, which read back as NaN
		write_grid(ws,self.as_view(),|ws,x,y,e|if !e.is_nan(){ws.get_cell_mut((x,y)).set_value_number(*e);});
	}
}
/// normalize a tensor for writing to a spreadsheet to rank 3 [sheets,columns,rows]. rank 2 [columns,rows] means a single sheet. panics on other ranks
fn sheeted<'a,E>(t:&'a Tens<E>)->ViewRef<'a,E>{
	let v=t.view_ref();
	match t.rank(){
		2=>v.unsqueeze_dim(0),
		3=>v,
		r=>panic!("cannot write a rank {r} tensor to a spreadsheet. expected rank 2 [columns,rows] or 3 [sheets,columns,rows]")
	}
}
/// write the components of a rank 2 view into a worksheet's cells. coordinates are 1-based column and row, matching ReadSheet
fn write_grid<E>(ws:&mut Worksheet,v:&View<E>,mut set:impl FnMut(&mut Worksheet,u32,u32,&E)){
	assert_eq!(v.rank(),2);
	let (cols,rows)=(v.dims()[0],v.dims()[1]);

	for x in 0..cols{
		for y in 0..rows{
			set(ws,(x+1) as u32,(y+1) as u32,&v[[x as isize,y as isize]]);
		}
	}
}
/// get the worksheet at the index, creating numbered worksheets as needed. panics if a worksheet cannot be created
fn worksheet_at<'a>(sheet:&'a mut Spreadsheet,index:usize)->&'a mut Worksheet{
	while sheet.get_sheet_count()<=index{
		let count=sheet.get_sheet_count()+1;
		if let Err(e)=sheet.new_sheet(format!("Sheet{count}")){panic!("cannot create worksheet {count} for sheet index {index}: {e}")}
	}
	sheet.get_sheet_mut(&index).expect("worksheet should exist after creation")
}
#[cfg(test)]
mod tests{
	#[test]
	fn find_table(){
		use crate::match_tensor::{CellPattern,self};

		let expected=vec![
			"Single Investment Property",	"",						"",			"",						"",
			"Maximum LTV/CLTV",				"",						">= 1.00",	"",						"",
			"Minimum Credit Score",			"Maximum Loan Amount",	"Purchase",	"Rate/Term Refinance",	"Cash-Out Refinance",
			"700",							"1000000",				"80",		"80",					"80*",
			"",								"1500000",				"80",		"80",					"75",
			"",								"2000000",				"75",		"70",					"70",
			"",								"3000000",				"70",		"65",					"65",
			"",								"3500000",				"70",		"65",					"NA",
			"680",							"1000000",				"75",		"75",					"75",
			"",								"1500000",				"75",		"75",					"75",
			"",								"2000000",				"75",		"75",					"75",
			"",								"2500000",				"70",		"65",					"65",
			"",								"3000000",				"65",		"NA",					"NA",
			"640",							"1000000",				"75",		"70",					"70",
			"",								"1500000",				"70",		"70",					"70",
			"",								"2000000",				"65",		"NA",					"NA",
			"",								"3000000",				"60",		"NA",					"NA",
		];
		let matrixfile="Matrix November 10th FINAL.xlsx";
		let pattern=vec![
			CellPattern::Text("Single Investment Property".into()),CellPattern::Anything,CellPattern::Anything,CellPattern::Anything,CellPattern::Anything,
			CellPattern::Text("Maximum LTV".into()),CellPattern::Anything,CellPattern::Text(">=1.0".into()),CellPattern::Anything,CellPattern::Anything,
			CellPattern::Text("Minimum credit score".into()),CellPattern::Text("Maximum Loan Amount".into()),CellPattern::Text("Purchase".into()),CellPattern::Text("Rate/Term Refinance".into()),CellPattern::Text("Cash-Out Refinance".into()),
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
			CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,CellPattern::Numeric,
		];

		let mut data:Tens<String>=Tens::load_sheet(matrixfile);
		let mut pattern:Tens<CellPattern>=Tens::from(pattern);

		data.slice(&[0..3,0..5,0..30]);
		pattern.reshape([17,5]);
		pattern.swap_dims(0,1);

		let (table, _cost)=match_tensor::grab_table_default(data,pattern);

		assert_eq!(table.view_ref().swap_dims(-1,-2).flat_vec(None),expected);
	}
	#[test]
	fn read_matrix(){
		let matrixfile="Matrix November 10th FINAL.xlsx";
		let numbers:Tens<f32>=Tens::load_sheet(matrixfile);
		let text:Tens<String>=Tens::load_sheet(matrixfile);

		assert!(numbers[[0,0,0]].is_nan());
		assert!(numbers[[0,0,1]].is_nan());
		assert!(numbers[[0,1,0]].is_nan());
		assert_eq!(numbers.tensor().slice(&[1..2,2..4,3..8]).swap_dims(-1,-2).tens().flat_vec(None),vec![80.0,80.0,80.0,80.0,75.0,70.0,70.0,65.0,70.0,65.0]);
		assert_eq!(text[[0,0,1]],"test");
	}
	#[test]
	fn write_read_round_trip_spreadsheet(){
		let data:Tens<String>=Tens::new(vec!["a".into(),"b".into(),"c".into(),"d".into(),"e".into(),"f".into()],[1,2,3]);
		let mut sheet=Spreadsheet::default();
		data.write_sheet(&mut sheet);
		let back:Tens<String>=Tens::from_sheet(&sheet);
		assert_eq!(back,data);
	}
	#[test]
	fn write_read_round_trip_rank2_spreadsheet(){
		let flat:Tens<String>=Tens::new(vec!["a".into(),"b".into(),"c".into(),"d".into(),"e".into(),"f".into()],[2,3]);
		let mut sheet=Spreadsheet::default();
		flat.write_sheet(&mut sheet);
		let back:Tens<String>=Tens::from_sheet(&sheet);
		assert_eq!(back.dims(),[1,2,3]);
		assert_eq!(back.as_view().squeeze_dim(0),flat);
	}
	#[test]
	fn write_read_round_trip_numbers(){
		let data:Tens<f64>=Tens::new(vec![1.0,f64::NAN,3.0,4.0],[2,2]);
		let mut sheet=Spreadsheet::default();
		data.write_sheet(&mut sheet);
		let back:Tens<f64>=Tens::from_sheet(&sheet);
		assert_eq!(back.dims(),[1,2,2]);
		assert_eq!(back[[0,0,0]],1.0);
		assert!(back[[0,0,1]].is_nan(),"NaN cells are left empty and read back as NaN");
		assert_eq!(back[[0,1,0]],3.0);
		assert_eq!(back[[0,1,1]],4.0);

		let data32:Tens<f32>=Tens::new(vec![1.0,2.0,3.0],[1,3]);
		let mut ws=Worksheet::default();
		data32.write_sheet(&mut ws);
		assert_eq!(ws.get_cell((1,1)).unwrap().get_value_number(),Some(1.0));
		assert_eq!(ws.get_cell((1,2)).unwrap().get_value_number(),Some(2.0));
		assert_eq!(ws.get_cell((1,3)).unwrap().get_value_number(),Some(3.0));
		assert!(ws.get_cell((2,1)).is_none());
	}
	use super::*;
}
/// provide function for loading spreadsheet to tensor by path refs
pub trait LoadSheet<S>{
	/// loads a tensor from the spreadsheet file
	fn load_sheet(sheetpath:S)->Self;
}
/// how to read the columns of a spreadsheet into a tensor. dims: [sheets, columns, rows]
pub trait ReadSheet<S>{
	/// reads the excel sheet into a tensor
	fn from_sheet(sheet:S)->Self where Self:Default{
		let mut tensor=Self::default();

		tensor.read_sheet(&mut [0,0,0],sheet);
		tensor
	}
	/// reads the tensor from excel format
	fn read_sheet(&mut self,indices:&mut [isize],sheet:S);
}
/// how to write the columns of a tensor into a spreadsheet. dims: [sheets, columns, rows] for `&mut Spreadsheet` (rank 2 [columns,rows] means a single sheet), [columns,rows] for `&mut Worksheet`. NaN components are left as empty cells, which read back as NaN
pub trait WriteSheet<S>{
	/// writes the tensor into the spreadsheet
	fn write_sheet(&self,sheet:&mut S);
}
use crate::builtin_tensor::{Tens,View,view::ViewRef};
use std::{
	io::{Error as IOError,ErrorKind as IOErrorKind,Result as IOResult},path::Path
};
use umya_spreadsheet::{Cell,Spreadsheet,Worksheet,reader::xlsx};
