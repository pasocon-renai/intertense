/// element-wise arithmetic ops. scalar on the right: `tensor op scalar` for any `TensorScalar` (implemented for all primitive numeric types; other element types such as fixed point types can implement it to opt in, which a generic `S` bound cannot express: a fully generic scalar impl conflicts with the tensor-tensor impls under coherence). scalar on the left: `scalar op tensor` for the primitive scalar types, with the tensor's element type fixed to the scalar's type (the orphan rule forbids a generic scalar self type, and a generic element type in the self type's bounds overflows trait resolution). tensor on both sides: `tensor op tensor` for same element types, with numpy style mutual broadcasting over the `View::map_2` mutual broadcast (fast path when both layouts are normalized with the same dims); incompatible dims panic. view ops take the element by clone since views are shared; the result of a scalar or neg op is a fresh contiguous tensor of the same dims, and the result of a tensor-tensor op is a fresh contiguous tensor of the broadcast shape
impl<E,S:TensorScalar> Add<S> for Tensor<E> where E: Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Self{self.map(|e|e+other.clone())}
	type Output=Self;
}
impl<E,S:TensorScalar> Add<S> for Tens<E> where E: Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Self{self.tensor().map(|e|e+other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:TensorScalar> Add<S> for ViewRef<'a,E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{self.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:TensorScalar> Add<S> for ViewMut<'a,E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{self.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Add<S> for &Tensor<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Add<S> for &Tens<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Add<S> for &View<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{self.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Add<S> for &mut View<E> where E: Clone+Add<S,Output=E>{
	#[track_caller]
	fn add(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()+other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Sub<S> for Tensor<E> where E: Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Self{self.map(|e|e-other.clone())}
	type Output=Self;
}
impl<E,S:TensorScalar> Sub<S> for Tens<E> where E: Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Self{self.tensor().map(|e|e-other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:TensorScalar> Sub<S> for ViewRef<'a,E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{self.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:TensorScalar> Sub<S> for ViewMut<'a,E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{self.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Sub<S> for &Tensor<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Sub<S> for &Tens<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Sub<S> for &View<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{self.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Sub<S> for &mut View<E> where E: Clone+Sub<S,Output=E>{
	#[track_caller]
	fn sub(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()-other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Mul<S> for Tensor<E> where E: Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Self{self.map(|e|e*other.clone())}
	type Output=Self;
}
impl<E,S:TensorScalar> Mul<S> for Tens<E> where E: Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Self{self.tensor().map(|e|e*other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:TensorScalar> Mul<S> for ViewRef<'a,E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{self.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:TensorScalar> Mul<S> for ViewMut<'a,E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{self.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Mul<S> for &Tensor<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Mul<S> for &Tens<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Mul<S> for &View<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{self.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Mul<S> for &mut View<E> where E: Clone+Mul<S,Output=E>{
	#[track_caller]
	fn mul(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()*other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Div<S> for Tensor<E> where E: Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Self{self.map(|e|e/other.clone())}
	type Output=Self;
}
impl<E,S:TensorScalar> Div<S> for Tens<E> where E: Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Self{self.tensor().map(|e|e/other.clone()).tens()}
	type Output=Self;
}
impl<'a,E,S:TensorScalar> Div<S> for ViewRef<'a,E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{self.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<'a,E,S:TensorScalar> Div<S> for ViewMut<'a,E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{self.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Div<S> for &Tensor<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Div<S> for &Tens<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{let view:&View<E>=self;view.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Div<S> for &View<E> where E: Clone+Div<S,Output=E>{
	#[track_caller]
	fn div(self,other:S)->Tensor<E>{self.map(|e|e.clone()/other.clone()).tensor()}
	type Output=Tensor<E>;
}
impl<E,S:TensorScalar> Div<S> for &mut View<E> where E: Clone+Div<S,Output=E>{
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
macro_rules! impl_binary_tensor_arithmetic{
	($trait:ident $method:ident $op:tt) => {
																			// same element type on both sides, broadcast over the mutual broadcast shape. owned forms keep their own type; views and references produce a fresh Tensor
		impl<E: $trait<E,Output=E>+Clone> $trait<Tensor<E>> for Tensor<E>{
			#[track_caller]
			fn $method(self,other:Tensor<E>)->Self{self.map_2(&other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Self;
		}
		impl<E: $trait<E,Output=E>+Clone> $trait<Tens<E>> for Tens<E>{
			#[track_caller]
			fn $method(self,other:Tens<E>)->Self{self.map_2(&other,|a,b|a.clone()$op b.clone())}
			type Output=Self;
		}
		impl<'a,'b,E: $trait<E,Output=E>+Clone> $trait<ViewRef<'b,E>> for ViewRef<'a,E>{
			#[track_caller]
			fn $method(self,other:ViewRef<'b,E>)->Tensor<E>{self.map_2(&other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Tensor<E>;
		}
		impl<'a,'b,E: $trait<E,Output=E>+Clone> $trait<ViewMut<'b,E>> for ViewMut<'a,E>{
			#[track_caller]
			fn $method(self,other:ViewMut<'b,E>)->Tensor<E>{self.map_2(&other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Tensor<E>;
		}
		impl<E: $trait<E,Output=E>+Clone> $trait<&Tensor<E>> for &Tensor<E>{
			#[track_caller]
			fn $method(self,other:&Tensor<E>)->Tensor<E>{self.map_2(other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Tensor<E>;
		}
		impl<E: $trait<E,Output=E>+Clone> $trait<&Tens<E>> for &Tens<E>{
			#[track_caller]
			fn $method(self,other:&Tens<E>)->Tensor<E>{self.map_2(other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Tensor<E>;
		}
		impl<E: $trait<E,Output=E>+Clone> $trait<&View<E>> for &View<E>{
			#[track_caller]
			fn $method(self,other:&View<E>)->Tensor<E>{self.map_2(other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Tensor<E>;
		}
		impl<E: $trait<E,Output=E>+Clone> $trait<&mut View<E>> for &mut View<E>{
			#[track_caller]
			fn $method(self,other:&mut View<E>)->Tensor<E>{self.map_2(other,|a,b|a.clone()$op b.clone()).tensor()}
			type Output=Tensor<E>;
		}
	};
}
impl_binary_tensor_arithmetic!(Add add +);
impl_binary_tensor_arithmetic!(Sub sub -);
impl_binary_tensor_arithmetic!(Mul mul *);
impl_binary_tensor_arithmetic!(Div div /);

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

	#[test]
	fn binary_tensor_tensor_same_dims(){
		let t=Tensor::new(vec![1,2,3,4,5,6],[2,3]);
		let u=Tensor::new(vec![10,20,30,40,50,60],[2,3]);
		assert_eq!(t.clone()+u.clone(),Tensor::new(vec![11,22,33,44,55,66],[2,3]));
		assert_eq!(t.clone()-u.clone(),Tensor::new(vec![-9,-18,-27,-36,-45,-54],[2,3]));
		assert_eq!(t.clone()*u.clone(),Tensor::new(vec![10,40,90,160,250,360],[2,3]));
		assert_eq!(u.clone()/t.clone(),Tensor::new(vec![10,10,10,10,10,10],[2,3]));
	}
	#[test]
	fn binary_tensor_tensor_broadcasting(){
		let t=Tensor::new(vec![1,2,3,4,5,6],[2,3]);
		// rank broadcast: (2,3) + (3,)
		let row=Tensor::vector(vec![10,20,30]);
		assert_eq!(t.clone()+row.clone(),Tensor::new(vec![11,22,33,14,25,36],[2,3]));
		assert_eq!(row.clone()+t.clone(),Tensor::new(vec![11,22,33,14,25,36],[2,3]));
		// singleton dims: (2,1) + (1,3) -> (2,3)
		let col=Tensor::new(vec![100,200],[2,1]);
		let row2=Tensor::new(vec![1,2,3],[1,3]);
		assert_eq!(col.clone()+row2.clone(),Tensor::new(vec![101,102,103,201,202,203],[2,3]));
		// scalar broadcast: (2,2) + ()
		let m=Tensor::new(vec![1,2,3,4],[2,2]);
		assert_eq!(m.clone()+Tensor::scalar(10),Tensor::new(vec![11,12,13,14],[2,2]));
		assert_eq!(Tensor::scalar(10)+m.clone(),Tensor::new(vec![11,12,13,14],[2,2]));
	}
	#[test]
	fn binary_tensor_tensor_nonnormalized_layouts(){
		// the non-normalized input takes map_2's slow path; the row broadcasts over the last axis
		let t=Tens::from_inner(vec![101,102,201,202,301,302,111,112,211,212,311,312],Layout::from_inner(vec![3,2,2],vec![2,6,1])).tensor();
		let row=Tensor::vector(vec![1,10]);
		let u=t.clone()+row;
		assert_eq!(u.dims(),[3,2,2]);
		assert_eq!(u[[0,0,0]],102);	// 101 + 1
		assert_eq!(u[[0,0,1]],112);	// 102 + 10
		assert_eq!(u[[2,1,1]],322);	// 312 + 10
	}
	#[test]
	fn binary_tensor_tensor_all_type_forms(){
		let t=Tensor::vector(vec![1,2,3]);
		let u=Tensor::vector(vec![4,5,6]);
		assert_eq!(&t+&u,Tensor::vector(vec![5,7,9]));
		let tens=t.clone().tens();
		let ut=u.clone().tens();
		assert_eq!(tens.clone()+ut.clone(),Tens::vector(vec![5,7,9]));
		assert_eq!(&tens+&ut,Tensor::vector(vec![5,7,9]));
		assert_eq!(t.as_view()+u.as_view(),Tensor::vector(vec![5,7,9]));
		let vr=t.view_ref();
		let ur=u.view_ref();
		assert_eq!(vr+ur,Tensor::vector(vec![5,7,9]));
		let mut t2=Tensor::vector(vec![1,2,3]);
		let mut u2=Tensor::vector(vec![4,5,6]);
		assert_eq!(t2.as_mut_view()+u2.as_mut_view(),Tensor::vector(vec![5,7,9]));
	}
	#[test]
	#[should_panic]
	fn binary_tensor_tensor_broadcast_mismatch_panics(){
		let t=Tensor::vector(vec![1,2,3]);
		let u=Tensor::vector(vec![1,2]);
		let _=t+u;
	}

	use crate::builtin_tensor::Layout;
	use super::{Tens,Tensor};
}

/// marker for element types usable as the right operand of tensor scalar ops
pub trait TensorScalar: Clone{}
impl TensorScalar for i8{}
impl TensorScalar for i16{}
impl TensorScalar for i32{}
impl TensorScalar for i64{}
impl TensorScalar for i128{}
impl TensorScalar for isize{}
impl TensorScalar for u8{}
impl TensorScalar for u16{}
impl TensorScalar for u32{}
impl TensorScalar for u64{}
impl TensorScalar for u128{}
impl TensorScalar for usize{}
impl TensorScalar for f32{}
impl TensorScalar for f64{}

use std::ops::{Add,AddAssign,Div,DivAssign,Mul,MulAssign,Neg,Sub,SubAssign};
use super::{
	Tens,Tensor,view::{View,ViewMut,ViewRef}
};
