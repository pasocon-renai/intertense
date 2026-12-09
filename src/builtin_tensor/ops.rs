/// element-wise arithmetic ops. scalar on the right: `tensor op scalar` with a generic scalar. scalar on the left: `scalar op tensor` for the primitive scalar types, with the tensor's element type fixed to the scalar's type (the orphan rule forbids a generic scalar self type, and a generic element type in the self type's bounds overflows trait resolution). view ops take the element by clone since views are shared; the result of any op is a fresh contiguous tensor of the same dims. tensor-tensor binary ops are intentionally not implemented yet: broadcasting semantics for mismatched ranks are still an open design question
impl<E,S:Clone> Add<S> for Tensor<E> where E: Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Self{self.map(|e|e+other.clone())}
	type Output=Self;
}
impl<E,S:Clone> Add<S> for Tens<E> where E: Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Self{self.tensor().map(|e|e+other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:Clone> Add<S> for ViewRef<'a,E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{self.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:Clone> Add<S> for ViewMut<'a,E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{self.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Add<S> for &Tensor<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Add<S> for &Tens<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Add<S> for &View<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{self.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Add<S> for &mut View<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Sub<S> for Tensor<E> where E: Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Self{self.map(|e|e-other.clone())}
	type Output=Self;
}
impl<E,S:Clone> Sub<S> for Tens<E> where E: Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Self{self.tensor().map(|e|e-other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:Clone> Sub<S> for ViewRef<'a,E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{self.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:Clone> Sub<S> for ViewMut<'a,E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{self.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Sub<S> for &Tensor<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Sub<S> for &Tens<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Sub<S> for &View<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{self.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Sub<S> for &mut View<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Mul<S> for Tensor<E> where E: Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Self{self.map(|e|e*other.clone())}
	type Output=Self;
}
impl<E,S:Clone> Mul<S> for Tens<E> where E: Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Self{self.tensor().map(|e|e*other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:Clone> Mul<S> for ViewRef<'a,E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{self.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:Clone> Mul<S> for ViewMut<'a,E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{self.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Mul<S> for &Tensor<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Mul<S> for &Tens<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Mul<S> for &View<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{self.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Mul<S> for &mut View<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Div<S> for Tensor<E> where E: Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Self{self.map(|e|e/other.clone())}
	type Output=Self;
}
impl<E,S:Clone> Div<S> for Tens<E> where E: Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Self{self.tensor().map(|e|e/other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:Clone> Div<S> for ViewRef<'a,E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{self.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:Clone> Div<S> for ViewMut<'a,E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{self.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Div<S> for &Tensor<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Div<S> for &Tens<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Div<S> for &View<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{self.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Clone> Div<S> for &mut View<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:Copy> AddAssign<S> for Tensor<E> where E: AddAssign<S>{
	fn add_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e+=other);}
}
impl<E,S:Copy> AddAssign<S> for Tens<E> where E: AddAssign<S>{
	fn add_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e+=other);}
}
impl<E,S:Copy> AddAssign<S> for View<E> where E: AddAssign<S>{
	fn add_assign(&mut self,other:S){self.map_in_place(|e|*e+=other);}
}
impl<'a,E,S:Copy> AddAssign<S> for ViewMut<'a,E> where E: AddAssign<S>{
	fn add_assign(&mut self,other:S){self.map_in_place(|e|*e+=other);}
}
impl<E,S:Copy> SubAssign<S> for Tensor<E> where E: SubAssign<S>{
	fn sub_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e-=other);}
}
impl<E,S:Copy> SubAssign<S> for Tens<E> where E: SubAssign<S>{
	fn sub_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e-=other);}
}
impl<E,S:Copy> SubAssign<S> for View<E> where E: SubAssign<S>{
	fn sub_assign(&mut self,other:S){self.map_in_place(|e|*e-=other);}
}
impl<'a,E,S:Copy> SubAssign<S> for ViewMut<'a,E> where E: SubAssign<S>{
	fn sub_assign(&mut self,other:S){self.map_in_place(|e|*e-=other);}
}
impl<E,S:Copy> MulAssign<S> for Tensor<E> where E: MulAssign<S>{
	fn mul_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e*=other);}
}
impl<E,S:Copy> MulAssign<S> for Tens<E> where E: MulAssign<S>{
	fn mul_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e*=other);}
}
impl<E,S:Copy> MulAssign<S> for View<E> where E: MulAssign<S>{
	fn mul_assign(&mut self,other:S){self.map_in_place(|e|*e*=other);}
}
impl<'a,E,S:Copy> MulAssign<S> for ViewMut<'a,E> where E: MulAssign<S>{
	fn mul_assign(&mut self,other:S){self.map_in_place(|e|*e*=other);}
}
impl<E,S:Copy> DivAssign<S> for Tensor<E> where E: DivAssign<S>{
	fn div_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e/=other);}
}
impl<E,S:Copy> DivAssign<S> for Tens<E> where E: DivAssign<S>{
	fn div_assign(&mut self,other:S){self.as_mut_view().map_in_place(|e|*e/=other);}
}
impl<E,S:Copy> DivAssign<S> for View<E> where E: DivAssign<S>{
	fn div_assign(&mut self,other:S){self.map_in_place(|e|*e/=other);}
}
impl<'a,E,S:Copy> DivAssign<S> for ViewMut<'a,E> where E: DivAssign<S>{
	fn div_assign(&mut self,other:S){self.map_in_place(|e|*e/=other);}
}
impl<E: Neg<Output=E>> Neg for Tensor<E>{
	#[track_caller]
	fn neg(self)->Self{self.map(|e|-e)}
	type Output=Self;
}
impl<E: Neg<Output=E>> Neg for Tens<E>{
	#[track_caller]
	fn neg(self)->Self{self.tensor().map(|e|-e).tens()}
	type Output=Self;
}
impl<'a,E: Clone+Neg<Output=E>> Neg for ViewRef<'a,E>{
	#[track_caller]
	fn neg(self)->Tensor<E>{self.map(|e|-e.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E: Clone+Neg<Output=E>> Neg for ViewMut<'a,E>{
	#[track_caller]
	fn neg(self)->Tensor<E>{self.map(|e|-e.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E: Clone+Neg<Output=E>> Neg for &Tensor<E>{
	#[track_caller]
	fn neg(self)->Tensor<E>{let view:&View<E>=self;view.map(|e|-e.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E: Clone+Neg<Output=E>> Neg for &Tens<E>{
	#[track_caller]
	fn neg(self)->Tensor<E>{let view:&View<E>=self;view.map(|e|-e.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E: Clone+Neg<Output=E>> Neg for &View<E>{
	#[track_caller]
	fn neg(self)->Tensor<E>{self.map(|e|-e.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E: Clone+Neg<Output=E>> Neg for &mut View<E>{
	#[track_caller]
	fn neg(self)->Tensor<E>{let view:&View<E>=self;view.map(|e|-e.clone()).tensor()}
	type Output=Tensor<E>;
}
macro_rules! impl_reverse_arithmetic{
	($scalar:ty) => {
		impl_reverse_arithmetic!(@impl Add add + $scalar);
		impl_reverse_arithmetic!(@impl Sub sub - $scalar);
		impl_reverse_arithmetic!(@impl Mul mul * $scalar);
		impl_reverse_arithmetic!(@impl Div div / $scalar);
	};
	(@impl $trait:tt $method:ident $op:tt $scalar:ty) => {
		impl $trait<Tensor<$scalar>> for $scalar{
			fn $method(self,other:Tensor<$scalar>)->Tensor<$scalar>{other.map(|e|self$op e)}
			type Output=Tensor<$scalar>;
		}
		impl $trait<Tens<$scalar>> for $scalar{
			fn $method(self,other:Tens<$scalar>)->Tens<$scalar>{other.tensor().map(|e|self$op e).tens()}
			type Output=Tens<$scalar>;
		}
		impl<'a> $trait<ViewRef<'a,$scalar>> for $scalar{
			fn $method(self,other:ViewRef<'a,$scalar>)->Tensor<$scalar>{other.map(|e|self$op e.clone()).tensor()}
			type Output=Tensor<$scalar>;
		}
		impl<'a> $trait<ViewMut<'a,$scalar>> for $scalar{
			fn $method(self,other:ViewMut<'a,$scalar>)->Tensor<$scalar>{other.map(|e|self$op e.clone()).tensor()}
			type Output=Tensor<$scalar>;
		}
	};
}
impl_reverse_arithmetic!(i8);
impl_reverse_arithmetic!(i16);
impl_reverse_arithmetic!(i32);
impl_reverse_arithmetic!(i64);
impl_reverse_arithmetic!(i128);
impl_reverse_arithmetic!(isize);
impl_reverse_arithmetic!(u8);
impl_reverse_arithmetic!(u16);
impl_reverse_arithmetic!(u32);
impl_reverse_arithmetic!(u64);
impl_reverse_arithmetic!(u128);
impl_reverse_arithmetic!(usize);
impl_reverse_arithmetic!(f32);
impl_reverse_arithmetic!(f64);

#[cfg(test)]
mod tests{
	#[test]
	fn assign_ops(){
		let mut t=Tensor::vector(vec![1,2,3]);
		t+=2;
		t-=1;
		t*=3;
		t/=2;
		assert_eq!(t,Tensor::vector(vec![3,4,6]));
		let mut tens=Tens::vector(vec![1,2,3]);
		tens+=2;
		tens-=1;
		tens*=3;
		tens/=2;
		assert_eq!(tens,Tens::vector(vec![3,4,6]));
	}
	#[test]
	fn binary_ops_forward(){
		let t=Tensor::vector(vec![1,2,3]);
		assert_eq!(t.clone()+2,Tensor::vector(vec![3,4,5]));
		assert_eq!(t.clone()-2,Tensor::vector(vec![-1,0,1]));
		assert_eq!(t.clone()*2,Tensor::vector(vec![2,4,6]));
		assert_eq!(t.clone()/2,Tensor::vector(vec![0,1,1]));
		let t=Tensor::vector(vec![1.5,2.5,3.5]);
		assert_eq!(t.clone()+0.5,Tensor::vector(vec![2.0,3.0,4.0]));
		assert_eq!(t.clone()/2.0,Tensor::vector(vec![0.75,1.25,1.75]));
	}
	#[test]
	fn binary_ops_reverse(){
		let t=Tensor::vector(vec![1,2,3]);
		assert_eq!(2+t.clone(),Tensor::vector(vec![3,4,5]));
		assert_eq!(2-t.clone(),Tensor::vector(vec![1,0,-1]));
		assert_eq!(2*t.clone(),Tensor::vector(vec![2,4,6]));
		assert_eq!(6/t.clone(),Tensor::vector(vec![6,3,2]));
		let t=Tensor::vector(vec![1.5,2.5,3.5]);
		assert_eq!(1.0/t.clone(),Tensor::vector(vec![2.0/3.0,0.4,2.0/7.0]));
		assert_eq!(2.0-t.clone(),Tensor::vector(vec![0.5,-0.5,-1.5]));
	}
	#[test]
	fn neg_op(){
		let t=Tensor::vector(vec![1,-2,3]);
		assert_eq!(-t,Tensor::vector(vec![-1,2,-3]));
		let t=Tensor::vector(vec![1.5,-2.5]);
		assert_eq!(-t,Tensor::vector(vec![-1.5,2.5]));
	}
	#[test]
	fn ops_preserve_dims_and_work_on_noncanonical_layouts(){
		let t=Tens::from_inner(vec![101,102,201,202,301,302,111,112,211,212,311,312],Layout::from_inner(vec![3,2,2],vec![2,6,1])).tensor();
		let u=t.clone()+100;
		assert_eq!(u.dims(),[3,2,2]);
		assert_eq!(u[[0,0,0]],201);
		assert_eq!(u[[2,1,1]],412);
		assert_eq!((t.clone()+100)*2,(t.clone()*2)+200);
	}
	#[test]
	fn ops_all_type_forms(){
		let t=Tensor::vector(vec![1,2,3]);
		let view=t.as_view();
		assert_eq!(view+2,Tensor::vector(vec![3,4,5]));
		let viewref=t.view_ref();
		assert_eq!(viewref.clone()/1,Tensor::vector(vec![1,2,3]));
		assert_eq!(1+viewref.clone(),Tensor::vector(vec![2,3,4]));
		let mut t2=Tensor::vector(vec![1,2,3]);
		let viewmut=t2.as_mut_view();
		assert_eq!(viewmut*2,Tensor::vector(vec![2,4,6]));
		assert_eq!(-viewref.clone(),Tensor::vector(vec![-1,-2,-3]));
		let tens=t.clone().tens();
		assert_eq!(tens.clone()+2,Tens::vector(vec![3,4,5]));
		let tensview=tens.as_view();
		assert_eq!(tensview-1,Tensor::vector(vec![0,1,2]));
		let tref=&t;
		assert_eq!(tref+4,Tensor::vector(vec![5,6,7]));
		assert_eq!(tref-4,Tensor::vector(vec![-3,-2,-1]));
	}

	use crate::builtin_tensor::Layout;
	use super::{Tens,Tensor};
}

use std::ops::{Add,AddAssign,Div,DivAssign,Mul,MulAssign,Neg,Sub,SubAssign};
use super::{Tens,Tensor,view::{View,ViewMut,ViewRef}};
