
//#[track_caller]
/// search for a component's position within a tensor view, then access another component in another view with that position
pub fn xlookup<'a,E:Display,X:Display+PartialOrd<E>+PartialOrd<X>>(lookupquery:&E,lookupvalues:&View<X>,returnvalues:&'a View<X>,notfound:impl Into<Option<&'a X>>,mmode:impl Into<Option<i32>>,smode:impl Into<Option<i32>>)->Option<&'a X>{xmatch(lookupquery,lookupvalues,mmode,smode).map(|ix|&returnvalues[ix]).or_else(||notfound.into())}
//#[track_caller]
/// search for a component's position within a tensor view. Supported m modes: -2=wildcard pattern match of each value's Display against the query, returning the first match in search order (see wildcard_match for pattern syntax), -1=find query's floor, 0 (default)=exact (==), 1=find query's ceil. Supported s modes: -1=reverse, 1 (default)=forward, 2=binary ascending, -2=binary descending. wildcard match requires a linear s mode +-1
pub fn xmatch <   E:Display,X:Display+PartialOrd<E>+PartialOrd<X>>(lookupquery:&E,lookupvalues:&View<X>,mmode:impl Into<Option<i32>>,smode:impl Into<Option<i32>>)->Option<Position>{
	let (mmode,smode)=(mmode.into().unwrap_or(0),smode.into().unwrap_or(1));
	let (binary,reverse)=match smode{
		-1=>(false,true),1=>(false,false),
		-2=>(true ,true),2=>(true ,false),
		x=>panic!("invalid search mode {x}. search mode must be +-1 or +-2")
	};
	if mmode==-2&&binary{panic!("wildcard match mode -2 requires a linear search mode. search mode must be +-1")}
	let ceilfloorcandidate=match mmode{
		-1=>Some(Ordering::Less),1=>Some(Ordering::Greater),
		-2=>None,
		0 =>None,
		x=>panic!("invalid match mode {x}. match mode must be +-1, 0, or -2 for wildcard")
	};
	let dims=lookupvalues.dims();
	let rank=dims.len();

	if dims.contains(&0){return None}

	if mmode==-2{
		let pattern=lookupquery.to_string();
		for ix in (!reverse).then(||lookupvalues.positions()).into_iter().flatten().chain(reverse.then(||lookupvalues.positions().rev()).into_iter().flatten()){
			if wildcard_match(&pattern,lookupvalues[&ix].to_string()){return Some(ix)}
		}
		return None
	}
	if binary{
		let ceilfloorcandidate=if reverse{ceilfloorcandidate.map(|r|r.reverse())}else{ceilfloorcandidate};
		match match_tensor::binary_search_by(|ix|{
			let r=lookupvalues[ix].partial_cmp(lookupquery);
			r.map(|r|if reverse{r.reverse()}else{r})
		},dims){
			Err(mut ix)=>if ix[0]==dims[0] as isize{
				if ceilfloorcandidate==Some(Ordering::Less){
					for n in 0..rank{ix[n]=(dims[n]-1) as isize}
					Some(ix)
				}else{
					None
				}
			}else{
				if ceilfloorcandidate==Some(Ordering::Less){
					ix.decrement(dims);
				}    {
					Some(ix)
				}
			},
			Ok(ix) =>Some(ix)
		}
	}else{
		let mut best:Option<(&X,Position)>=None;
		for ix in (!reverse).then(||lookupvalues.positions()).into_iter().flatten().chain(reverse.then(||lookupvalues.positions().rev()).into_iter().flatten()){
			let r=lookupvalues[&ix].partial_cmp(lookupquery);

			if r==None{continue}
			if r==Some(Ordering::Equal){return Some(ix)}
			if r==ceilfloorcandidate{
				let c=&lookupvalues[&ix];
				if best.as_ref().map(|&(b,ref _jx)|b.partial_cmp(c)==ceilfloorcandidate).unwrap_or(true){best=Some((c,ix))}
			}
		}
		best.map(|(_b,jx)|jx)
	}
}

#[derive(Clone,Copy,Debug,PartialEq)]
/// a token of a wildcard pattern
enum WildcardToken{
	/// any sequence of characters, including empty
	Any,
	/// exactly one character
	One,
	/// exactly one specific character
	Lit(char)
}
/// tokenize a wildcard pattern. `?` and `*` become wildcard tokens, `~` escapes the next character into a literal (a trailing `~` becomes a literal `~`), and anything else is a literal
fn wildcard_tokens(pattern:&str)->Vec<WildcardToken>{
	let mut tokens=Vec::with_capacity(pattern.len());
	let mut chars=pattern.chars();

	while let Some(c)=chars.next(){
		match c{
			'?'=>tokens.push(WildcardToken::One),
			'*'=>tokens.push(WildcardToken::Any),
			'~'=>tokens.push(WildcardToken::Lit(chars.next().unwrap_or('~'))),
			n=>tokens.push(WildcardToken::Lit(n))
		}
	}
	tokens
}
/// match a wildcard pattern against a whole string. `?` matches any single character, `*` matches any sequence of characters including empty, and `~` escapes the next character, so that `~?`, `~*`, and `~~` match the literal characters `?`, `*`, and `~`. A `~` at the end of the pattern with no character to escape matches a literal `~`. Matching is case-sensitive and compares unicode scalar values
pub fn wildcard_match<P:AsRef<str>,S:AsRef<str>>(pattern:P,text:S)->bool{
	let tokens=wildcard_tokens(pattern.as_ref());
	let text=text.as_ref().chars().collect::<Vec<char>>();
	let (mut pi,mut ti)=(0,0);
	let mut star=None;

	while ti<text.len(){
		match tokens.get(pi){
			Some(WildcardToken::Any)=>{star=Some((pi,ti));pi+=1}
			Some(token)=>{
				if match token{
					WildcardToken::One=>true,
					WildcardToken::Lit(l)=>*l==text[ti],
					WildcardToken::Any=>false
				}{
					pi+=1;
					ti+=1;
				}else{
					let Some((sp,st))=star else{return false};
					let nt=st+1;
					star=Some((sp,nt));
					pi=sp+1;
					ti=nt;
				}
			}
			None=>{
				let Some((sp,st))=star else{return false};
				let nt=st+1;
				star=Some((sp,nt));
				pi=sp+1;
				ti=nt;
			}
		}
	}
	while let Some(WildcardToken::Any)=tokens.get(pi){pi+=1}
	pi==tokens.len()
}

#[cfg(test)]
mod tests{
	#[test]
	fn wildcard_literals(){
		assert!(wildcard_match("abc","abc"));
		assert!(!wildcard_match("abc","abd"));
		assert!(!wildcard_match("abc","ab"));
		assert!(!wildcard_match("abc","abcd"));
		assert!(wildcard_match("",""));
		assert!(!wildcard_match("","a"));
		assert!(!wildcard_match("a",""));
	}
	#[test]
	fn wildcard_single_char(){
		assert!(wildcard_match("?","a"));
		assert!(wildcard_match("a?c","abc"));
		assert!(!wildcard_match("a?c","ac"));
		assert!(!wildcard_match("a?c","abcd"));
		assert!(wildcard_match("??","ab"));
		assert!(!wildcard_match("??","a"));
		assert!(!wildcard_match("?",""));
	}
	#[test]
	fn wildcard_any_sequence(){
		assert!(wildcard_match("*",""));
		assert!(wildcard_match("*","anything at all"));
		assert!(wildcard_match("a*","a"));
		assert!(wildcard_match("a*","abc"));
		assert!(wildcard_match("a*c","abc"));
		assert!(wildcard_match("a*c","ac"));
		assert!(!wildcard_match("a*c","ab"));
		assert!(!wildcard_match("a*c","acx"));
		assert!(wildcard_match("a**c","ac"));
		assert!(wildcard_match("*c","abc"));
		assert!(!wildcard_match("*c","ab"));
		assert!(wildcard_match("a*?c","axc"));
		assert!(!wildcard_match("a*?c","ac"));
	}
	#[test]
	fn wildcard_escape(){
		assert!(wildcard_match("~?","?"));
		assert!(!wildcard_match("~?","a"));
		assert!(wildcard_match("~*","*"));
		assert!(!wildcard_match("~*","**"));
		assert!(wildcard_match("~~","~"));
		assert!(!wildcard_match("~~","~~"));
		assert!(wildcard_match("~","~"));
		assert!(wildcard_match("a~?c","a?c"));
		assert!(!wildcard_match("a~?c","abc"));
		assert!(wildcard_match("a~*c","a*c"));
		assert!(wildcard_match("~?~*","?*"));
	}
	#[test]
	fn xmatch_wildcard_first_match_in_search_order(){
		let table=Tensor::vector(vec!["alpha 1".to_string(),"alpha 2".to_string(),"beta 1".to_string(),"alpha 3".to_string()]);
		assert_eq!(xmatch(&"alpha*".to_string(),&table,-2,1),Some(Position::try_from_coordinates(&[0]).unwrap()));
		let ix=xmatch(&"alpha*".to_string(),&table,-2,-1).unwrap();
		assert_eq!(table[ix.as_slice()].clone(),"alpha 3");
		assert_eq!(xmatch(&"b?t*".to_string(),&table,-2,1),Some(Position::try_from_coordinates(&[2]).unwrap()));
		assert_eq!(xmatch(&"alpha *".to_string(),&table,-2,1),Some(Position::try_from_coordinates(&[0]).unwrap()));
		assert_eq!(xmatch(&"alpha ~*".to_string(),&table,-2,1),None);
		assert_eq!(xmatch(&"gamma*".to_string(),&table,-2,1),None);
	}
	#[test]
	fn xlookup_wildcard(){
		let table=Tensor::vector(vec!["alpha 1".to_string(),"beta 1".to_string()]);
		assert_eq!(xlookup(&"alpha*".to_string(),&table,&table,None::<&String>,-2,1).map(String::clone),Some("alpha 1".to_string()));
		assert_eq!(xlookup(&"gamma*".to_string(),&table,&table,None::<&String>,-2,1),None);
	}
	#[test]
	#[should_panic]
	fn xmatch_wildcard_rejects_binary_search_mode(){
		let table=Tensor::vector(vec!["a".to_string()]);
		xmatch(&"a*".to_string(),&table,-2,2);
	}

	use crate::builtin_tensor::Tensor;
	use super::*;
}


use crate::{
	builtin_tensor::{Position,View},match_tensor
};
use std::{
	cmp::{Ordering,PartialOrd},fmt::Display
};
