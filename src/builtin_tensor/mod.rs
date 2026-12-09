// tensor operation errors
pub mod error;
// indexing utilities
pub mod position;
// buffer layout utilities
pub mod layout;
// element-wise arithmetic ops (std::ops)
pub mod ops;
// slice like slicing
//pub mod slice;
// owned tensor
pub mod tensor;
/// borrowed or transient tensor views
pub mod view;

pub use {
	error::{Error,Result},position::{PositionIter,Position},layout::Layout,tensor::{Tens,Tensor},view::View
};
